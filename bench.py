"""
NanoVLLM 性能基准测试
====================

测试 NanoVLLM 的推理吞吐量。

测试设置：
- 256 个序列
- 随机长度的输入（100-1024 tokens）
- 随机长度的输出（100-1024 tokens）
- 使用 CUDA Graph 加速（enforce_eager=False）

运行方式：
    python bench.py

输出示例：
    Total: 147234tok, Time: 12.34s, Throughput: 11932.12tok/s

对比 vLLM：
    取消注释 "from vllm import LLM, SamplingParams" 行
    并取消注释 prompt_token_ids 格式转换行
"""

import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
# from vllm import LLM, SamplingParams  # 取消注释以对比 vLLM


def main():
    """
    主函数：运行吞吐量基准测试
    """
    # 设置随机种子保证可重复
    seed(0)

    # 测试配置
    num_seqs = 256           # 序列数量
    max_input_len = 1024     # 最大输入长度
    max_ouput_len = 1024     # 最大输出长度

    # 模型路径
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")

    # 初始化 LLM
    # enforce_eager=False: 启用 CUDA Graph 加速
    # max_model_len=4096: 最大上下文长度
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    # 生成随机 prompt（使用 token ID 而不是文本）
    # 这样可以精确控制输入长度
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]

    # 为每个序列设置不同的采样参数
    # ignore_eos=True: 忽略 EOS，强制生成到 max_tokens
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]

    # 如果使用 vLLM，取消下行注释以转换输入格式
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    # 预热（第一次运行会触发编译）
    llm.generate(["Benchmark: "], SamplingParams())

    # 正式测试
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)

    # 计算吞吐量
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
