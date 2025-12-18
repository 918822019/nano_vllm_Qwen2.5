"""
模型执行器模块
==============

负责模型的加载、初始化和执行。

ModelRunner 是连接调度器和模型的桥梁，它负责：
1. 加载和初始化模型权重
2. 分配 KV 缓存显存
3. 准备模型输入（prefill 和 decode）
4. 执行模型前向传播
5. 管理 CUDA Graph 以加速 decode
6. 协调多 GPU 张量并行

核心概念：
- Prefill 准备：将多个序列的 token 拼接成一个批次
- Decode 准备：每个序列只取最后一个 token
- Slot Mapping：将 token 位置映射到 KV 缓存的物理位置
- CUDA Graph：捕获并重放 GPU 计算图，减少内核启动开销

张量并行通信：
- 主进程（rank 0）通过共享内存向工作进程发送命令
- 工作进程在循环中等待命令
- 使用 NCCL 进行模型内部的张量通信
"""

import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    """
    模型执行器

    负责模型的加载和推理执行。

    主要功能：
    1. 模型初始化和权重加载
    2. KV 缓存分配
    3. 输入准备（prefill/decode）
    4. 模型执行（支持 CUDA Graph）
    5. 多进程通信（张量并行）

    Attributes:
        config (Config): 配置对象
        block_size (int): KV 缓存块大小
        enforce_eager (bool): 是否禁用 CUDA Graph
        world_size (int): 张量并行的 GPU 数
        rank (int): 当前进程的 rank
        event: 进程同步事件
        model: 模型实例
        sampler (Sampler): 采样器
        kv_cache: KV 缓存张量
        graphs (dict): CUDA Graph 字典
        graph_vars (dict): CUDA Graph 变量
    """

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        """
        初始化模型执行器

        Args:
            config: 配置对象
            rank: 当前进程的 rank（0 为主进程）
            event:
                - 对于主进程：工作进程事件列表
                - 对于工作进程：自己的事件

        初始化流程：
        1. 初始化分布式通信（NCCL）
        2. 加载模型和权重
        3. 预热模型
        4. 分配 KV 缓存
        5. 捕获 CUDA Graph（如果启用）
        6. 设置进程间共享内存
        """
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # 初始化 PyTorch 分布式通信（使用 NCCL 后端）
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)

        # 保存并设置默认数据类型
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)  # 使用模型配置的数据类型（如 bfloat16）
        torch.set_default_device("cuda")

        # 创建模型实例
        self.model = Qwen3ForCausalLM(hf_config)
        # 加载模型权重
        load_model(self.model, config.model)
        # 创建采样器
        self.sampler = Sampler()
        # 预热模型（触发编译，测量内存使用）
        self.warmup_model()
        # 分配 KV 缓存
        self.allocate_kv_cache()
        # 捕获 CUDA Graph（如果未禁用）
        if not self.enforce_eager:
            self.capture_cudagraph()

        # 恢复默认设置
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        # 设置进程间共享内存通信
        if self.world_size > 1:
            if rank == 0:
                # 主进程创建共享内存
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)  # 1MB
                dist.barrier()  # 等待所有进程
            else:
                # 工作进程等待共享内存创建后再连接
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                # 工作进程进入命令循环
                self.loop()

    def exit(self):
        """
        清理资源并退出

        关闭共享内存，释放 CUDA Graph，
        同步所有进程后销毁分布式通信。
        """
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                # 只有主进程删除共享内存
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        """
        工作进程的命令循环

        工作进程（rank > 0）在此循环中等待主进程的命令。
        收到命令后执行相应方法，直到收到 exit 命令。
        """
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        """
        从共享内存读取命令

        共享内存格式：
        - 前 4 字节：数据长度
        - 后续字节：pickle 序列化的命令数据

        Returns:
            (method_name, args): 方法名和参数
        """
        assert self.world_size > 1 and self.rank > 0
        # 等待主进程设置事件
        self.event.wait()
        # 读取数据长度
        n = int.from_bytes(self.shm.buf[0:4], "little")
        # 反序列化命令
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        # 清除事件，准备接收下一个命令
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        """
        向共享内存写入命令

        主进程调用此方法向所有工作进程广播命令。

        Args:
            method_name: 要调用的方法名
            *args: 方法参数
        """
        assert self.world_size > 1 and self.rank == 0
        # 序列化命令
        data = pickle.dumps([method_name, *args])
        n = len(data)
        # 写入长度和数据
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        # 通知所有工作进程
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        """
        调用方法（支持多进程同步）

        主进程调用此方法时会同步通知所有工作进程。

        Args:
            method_name: 要调用的方法名
            *args: 方法参数

        Returns:
            方法的返回值
        """
        if self.world_size > 1 and self.rank == 0:
            # 主进程：先广播命令给工作进程
            self.write_shm(method_name, *args)
        # 所有进程都执行该方法
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        """
        预热模型

        使用最大批次大小运行一次模型，目的：
        1. 触发 JIT 编译（torch.compile）
        2. 测量峰值内存使用
        3. 让 GPU 进入稳定状态
        """
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        # 计算预热批次的序列数
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        # 创建虚拟序列
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        # 运行预热
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        """
        分配 KV 缓存显存

        根据可用显存和预热时测量的峰值内存，
        计算可以分配多少个 KV 缓存块。

        KV 缓存张量形状：
        [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        - 2: K 和 V 各一份
        - num_layers: 模型层数
        - num_blocks: 块数
        - block_size: 每块的 token 数
        - num_kv_heads: KV 头数（可能 < num_heads，用于 GQA）
        - head_dim: 每个头的维度
        """
        config = self.config
        hf_config = config.hf_config

        # 获取显存信息
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]  # 峰值分配
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # 当前分配

        # 计算 KV 头数和头维度（考虑张量并行）
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)

        # 计算每个块的字节数
        # 2（K+V）* 层数 * 块大小 * KV头数 * 头维度 * 数据类型字节数
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize

        # 计算可分配的块数
        # 可用 = 总量 * 利用率 - 已用 - (峰值 - 当前)
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # 分配 KV 缓存张量
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)

        # 将 KV 缓存分片分配给模型的各个注意力层
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]  # K 缓存
                module.v_cache = self.kv_cache[1, layer_id]  # V 缓存
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        """
        准备块表张量

        将所有序列的块表合并成一个二维张量，
        用于 Flash Attention 的块表参数。

        Args:
            seqs: 序列列表

        Returns:
            block_tables: [batch_size, max_num_blocks] 的 int32 张量
        """
        # 找出最大块数
        max_len = max(len(seq.block_table) for seq in seqs)
        # 填充到相同长度，-1 表示无效块
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # 使用 pin_memory 加速 CPU->GPU 传输
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        """
        准备 prefill 阶段的输入

        Prefill 处理完整的 prompt，需要准备：
        1. input_ids: 所有未缓存的 token（拼接在一起）
        2. positions: 每个 token 的位置
        3. cu_seqlens_q/k: 累积序列长度（用于 Flash Attention）
        4. slot_mapping: token 到 KV 缓存的映射
        5. block_tables: 用于读取缓存的 KV（前缀缓存）

        Args:
            seqs: 序列列表

        Returns:
            (input_ids, positions): 模型输入张量
        """
        input_ids = []
        positions = []
        cu_seqlens_q = [0]  # query 的累积长度（不含缓存）
        cu_seqlens_k = [0]  # key 的累积长度（含缓存）
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []  # token 到 KV 缓存物理位置的映射
        block_tables = None

        for seq in seqs:
            seqlen = len(seq)
            # 只取未缓存的 token 作为输入
            input_ids.extend(seq[seq.num_cached_tokens:])
            # 位置从缓存位置开始
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))

            # 计算序列长度（query 不含缓存，key 含缓存）
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            # 预热时没有 block_table
            if not seq.block_table:
                continue

            # 计算每个新计算的 token 在 KV 缓存中的位置
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size
                if i != seq.num_blocks - 1:
                    end = start + self.block_size
                else:
                    # 最后一个块可能不满
                    end = start + seq.last_block_num_tokens
                slot_mapping.extend(list(range(start, end)))

        # 如果有前缀缓存（cu_seqlens_k > cu_seqlens_q），需要块表
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            block_tables = self.prepare_block_tables(seqs)

        # 转换为张量并传输到 GPU
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        # 设置全局上下文（供 Attention 层使用）
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)

        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        """
        准备 decode 阶段的输入

        Decode 阶段每个序列只处理最后一个 token：
        1. input_ids: 每个序列的最后一个 token
        2. positions: 每个 token 的位置
        3. slot_mapping: 新 token 的 KV 缓存位置
        4. context_lens: 每个序列的上下文长度
        5. block_tables: 用于读取历史 KV

        Args:
            seqs: 序列列表

        Returns:
            (input_ids, positions): 模型输入张量
        """
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []

        for seq in seqs:
            # 只取最后一个 token
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            # 计算该 token 在 KV 缓存中的位置
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)

        # 转换为张量
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)

        # 设置全局上下文
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)

        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        """
        准备采样参数

        Args:
            seqs: 序列列表

        Returns:
            temperatures: 温度张量
        """
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        """
        运行模型前向传播

        根据阶段和配置选择执行方式：
        1. Prefill 阶段：直接执行
        2. Decode + 启用 CUDA Graph + batch_size <= 512：使用 CUDA Graph
        3. 其他情况：直接执行

        Args:
            input_ids: 输入 token ID
            positions: 位置 ID
            is_prefill: 是否为 prefill 阶段

        Returns:
            logits: 模型输出的 logits
        """
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # 直接执行模型
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            # 使用 CUDA Graph 加速 decode
            bs = input_ids.size(0)
            context = get_context()
            # 选择最小的能容纳当前 batch 的 graph
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars

            # 填充 graph 输入变量
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

            # 重放 CUDA Graph
            graph.replay()

            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        """
        执行一次推理

        这是 ModelRunner 的主要入口方法。

        Args:
            seqs: 要处理的序列列表
            is_prefill: 是否为 prefill 阶段

        Returns:
            token_ids: 采样得到的 token ID 列表（仅主进程返回）
        """
        # 准备输入
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None

        # 运行模型
        logits = self.run_model(input_ids, positions, is_prefill)

        # 采样（仅主进程执行）
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None

        # 清理上下文
        reset_context()

        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        """
        捕获 CUDA Graph

        CUDA Graph 可以将一系列 CUDA 操作捕获成一个图，
        之后可以通过 replay() 重放，减少 CPU 开销。

        为不同的 batch size 捕获不同的图：
        - 1, 2, 4, 8：小批次
        - 16, 32, ..., max_bs：大批次（16 的倍数）

        注意：CUDA Graph 只用于 decode 阶段，因为 prefill 的
        序列长度不固定，无法有效复用图。
        """
        config = self.config
        hf_config = config.hf_config

        # 计算最大 batch size（不超过 512）
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        # 创建 CUDA Graph 的输入/输出变量
        # 这些变量需要保持固定地址，graph 会记住它们
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)

        # 要捕获的 batch sizes
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None  # 共享显存池

        # 从大到小捕获（这样可以共享显存池）
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()

            # 设置上下文
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])

            # 预热（确保所有 lazy 初始化完成）
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

            # 捕获 graph
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

            # 第一个 graph 创建显存池，后续共享
            if self.graph_pool is None:
                self.graph_pool = graph.pool()

            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        # 保存变量引用（graph 会用到这些地址）
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
