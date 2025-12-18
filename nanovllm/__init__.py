"""
NanoVLLM: 一个轻量级的大语言模型推理引擎
======================================

这是一个简化版的 vLLM 实现，用于高效地进行大语言模型推理。
主要特性包括：
- PagedAttention: 高效的 KV 缓存管理
- Prefix Caching: 前缀缓存以复用计算结果
- 张量并行 (Tensor Parallel): 支持多 GPU 推理
- CUDA Graph: 加速 decode 阶段的推理
- Continuous Batching: 连续批处理以提高吞吐量

主要导出的类：
- LLM: 大语言模型推理引擎的主入口类
- SamplingParams: 采样参数配置类
"""

from nanovllm.llm import LLM
from nanovllm.sampling_params import SamplingParams
