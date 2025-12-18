"""
LLM 推理引擎模块
================

这是 NanoVLLM 的核心模块，实现了完整的推理流程。

LLMEngine 类协调以下组件：
- ModelRunner: 执行模型前向推理
- Scheduler: 调度请求和管理批处理
- Tokenizer: 文本分词和解码

推理流程：
1. 用户调用 generate() 或 add_request() 添加请求
2. Scheduler 将请求调度为批次
3. ModelRunner 执行模型推理
4. Sampler 从 logits 中采样得到 token
5. 重复直到所有序列完成

关键概念：
- Prefill 阶段：处理输入 prompt，计算所有 token 的 KV 缓存
- Decode 阶段：自回归生成，每次生成一个新 token
"""

import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    """
    大语言模型推理引擎

    LLMEngine 是整个推理系统的核心，负责：
    1. 初始化模型和相关组件
    2. 管理多进程张量并行
    3. 协调请求调度和模型执行
    4. 处理输入输出的 tokenization

    Attributes:
        ps (list): 工作进程列表（用于张量并行）
        events (list): 进程同步事件列表
        model_runner (ModelRunner): 模型执行器
        tokenizer: HuggingFace tokenizer
        scheduler (Scheduler): 请求调度器
    """

    def __init__(self, model, **kwargs):
        """
        初始化 LLM 推理引擎

        Args:
            model (str): 模型路径
            **kwargs: 配置参数，传递给 Config

        初始化流程：
        1. 解析配置参数
        2. 启动张量并行工作进程（如果 tensor_parallel_size > 1）
        3. 创建主进程的 ModelRunner
        4. 加载 tokenizer
        5. 初始化调度器
        6. 注册退出清理函数
        """
        # 从 kwargs 中提取 Config 支持的参数
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # 初始化张量并行工作进程
        self.ps = []  # 工作进程列表
        self.events = []  # 用于进程间同步的事件
        ctx = mp.get_context("spawn")  # 使用 spawn 方式创建进程，避免 CUDA 上下文问题

        # 为每个非主进程创建工作进程
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()  # 创建同步事件
            # 启动工作进程，运行 ModelRunner
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 创建主进程（rank=0）的 ModelRunner
        # 主进程的 event 是所有工作进程事件的列表
        self.model_runner = ModelRunner(config, 0, self.events)

        # 加载 tokenizer 用于文本编解码
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)

        # 设置 EOS token ID
        config.eos = self.tokenizer.eos_token_id

        # 初始化调度器
        self.scheduler = Scheduler(config)

        # 注册退出时的清理函数
        atexit.register(self.exit)

    def exit(self):
        """
        清理资源并退出

        向所有工作进程发送退出信号，等待它们结束，
        并释放 ModelRunner 的资源。
        """
        # 通知 ModelRunner 退出（会同步通知所有工作进程）
        self.model_runner.call("exit")
        del self.model_runner

        # 等待所有工作进程结束
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        添加一个推理请求到调度队列

        Args:
            prompt: 输入提示，可以是字符串或 token ID 列表
            sampling_params: 采样参数

        Note:
            如果 prompt 是字符串，会先进行 tokenization
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        # 创建 Sequence 对象并加入调度队列
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        """
        执行一步推理

        这是推理循环的核心函数：
        1. 调度器选择要处理的序列
        2. 模型执行器运行模型
        3. 后处理生成的 token

        Returns:
            outputs: 已完成序列的列表，每项为 (seq_id, completion_token_ids)
            num_tokens: 处理的 token 数量
                - 正数表示 prefill 阶段处理的 token 数
                - 负数表示 decode 阶段的序列数（取负便于区分）
        """
        # 调度器选择下一批要处理的序列
        seqs, is_prefill = self.scheduler.schedule()

        # 调用模型执行器运行推理
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 后处理：更新序列状态，检查是否完成
        self.scheduler.postprocess(seqs, token_ids)

        # 收集已完成序列的输出
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]

        # 计算处理的 token 数量
        # prefill: 所有序列的总 token 数
        # decode: 序列数的负值（每个序列只处理 1 个 token）
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)

        return outputs, num_tokens

    def is_finished(self):
        """
        检查是否所有请求都已处理完成

        Returns:
            bool: True 表示所有请求都已完成
        """
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        批量生成文本

        这是用户使用的主要 API。接受多个 prompt，返回生成的文本。

        Args:
            prompts: 输入提示列表，可以是字符串或 token ID 列表
            sampling_params: 采样参数，可以是单个参数（应用于所有）或参数列表
            use_tqdm: 是否显示进度条

        Returns:
            list[dict]: 生成结果列表，每项包含:
                - "text": 生成的文本
                - "token_ids": 生成的 token ID 列表

        Example:
            >>> outputs = llm.generate(["你好", "世界"], SamplingParams())
            >>> print(outputs[0]["text"])
        """
        # 初始化进度条
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)

        # 如果只提供一个 sampling_params，复制给所有 prompt
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)

        # 添加所有请求到调度队列
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        # 存储输出结果
        outputs = {}

        # 吞吐量统计
        prefill_throughput = decode_throughput = 0.

        # 主推理循环
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()

            # 更新吞吐量显示
            if use_tqdm:
                if num_tokens > 0:
                    # Prefill 阶段的吞吐量（token/s）
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    # Decode 阶段的吞吐量（token/s）
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })

            # 收集完成的序列
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)

        # 按序列 ID 排序输出，保持与输入顺序一致
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]

        # 解码 token 为文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]

        if use_tqdm:
            pbar.close()

        return outputs
