"""
配置模块
========

定义了 LLM 推理引擎的核心配置参数。
"""

import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    """
    LLM 推理引擎的配置类

    该配置类包含了模型推理所需的所有核心参数，包括内存管理、
    并行策略、批处理限制等。

    Attributes:
        model (str): 模型路径，必须是本地目录路径
        max_num_batched_tokens (int): 单次批处理允许的最大 token 数量
            默认值 16384，这决定了 prefill 阶段一次能处理多少 token
        max_num_seqs (int): 同时处理的最大序列数量
            默认值 512，即同时最多处理 512 个请求
        max_model_len (int): 模型支持的最大上下文长度
            默认值 4096，会与模型配置中的 max_position_embeddings 取较小值
        gpu_memory_utilization (float): GPU 显存利用率
            默认值 0.9，即使用 90% 的可用显存来分配 KV 缓存
        tensor_parallel_size (int): 张量并行的 GPU 数量
            默认值 1，设置为 N 表示使用 N 张 GPU 进行推理
        enforce_eager (bool): 是否强制使用 eager 模式（禁用 CUDA Graph）
            默认值 False，启用 CUDA Graph 可加速 decode 阶段
        hf_config (AutoConfig | None): HuggingFace 模型配置
            由 __post_init__ 自动加载
        eos (int): 结束符 token ID
            由 LLMEngine 初始化时设置
        kvcache_block_size (int): KV 缓存块的大小（token 数量）
            默认值 256，必须是 256 的倍数（Flash Attention 要求）
        num_kvcache_blocks (int): KV 缓存块的总数量
            由 ModelRunner 在分配显存后计算
    """
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        """
        配置初始化后的验证和处理

        执行以下操作：
        1. 验证模型路径是否存在
        2. 验证块大小是 256 的倍数（Flash Attention 要求）
        3. 验证张量并行大小在有效范围内
        4. 加载 HuggingFace 模型配置
        5. 调整最大模型长度
        6. 验证批处理 token 数不小于最大模型长度
        """
        # 验证模型路径必须是有效目录
        assert os.path.isdir(self.model)
        # 块大小必须是 256 的倍数，这是 Flash Attention 的要求
        assert self.kvcache_block_size % 256 == 0
        # 张量并行最多支持 8 张 GPU
        assert 1 <= self.tensor_parallel_size <= 8
        # 从模型目录加载 HuggingFace 配置
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 取用户设置和模型配置中的较小值作为最大上下文长度
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        # 确保单次批处理的 token 数能容纳至少一个最长序列
        assert self.max_num_batched_tokens >= self.max_model_len
