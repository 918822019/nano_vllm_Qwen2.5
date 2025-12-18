"""
LLM 模块
========

提供用户友好的 LLM 推理接口。

这个模块定义了 LLM 类，它是 NanoVLLM 的主要入口点。
LLM 类继承自 LLMEngine，暴露了简洁的 API 供用户使用。

使用示例:
    from nanovllm import LLM, SamplingParams

    # 初始化 LLM
    llm = LLM("/path/to/model")

    # 设置采样参数
    sampling_params = SamplingParams(temperature=0.8, max_tokens=256)

    # 生成文本
    outputs = llm.generate(["Hello, world!"], sampling_params)
    print(outputs[0]["text"])
"""

from nanovllm.engine.llm_engine import LLMEngine


class LLM(LLMEngine):
    """
    大语言模型推理的主入口类

    LLM 类继承自 LLMEngine，提供了完整的推理功能，包括：
    - 模型加载和初始化
    - 请求调度和批处理
    - 高效的 KV 缓存管理
    - 多 GPU 张量并行
    - CUDA Graph 加速

    Args:
        model (str): 模型路径，指向本地的 HuggingFace 模型目录
        **kwargs: 传递给 Config 的其他参数，如:
            - max_model_len: 最大上下文长度
            - tensor_parallel_size: 张量并行 GPU 数
            - gpu_memory_utilization: GPU 显存利用率

    Example:
        >>> llm = LLM("/path/to/qwen3", tensor_parallel_size=2)
        >>> outputs = llm.generate(["你好"], SamplingParams())
    """
    pass
