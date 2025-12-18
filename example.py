"""
NanoVLLM 使用示例
==================

这个示例展示了如何使用 NanoVLLM 进行文本生成。

使用步骤：
1. 加载模型
2. 设置采样参数
3. 准备 prompt（使用聊天模板格式化）
4. 调用 generate 生成文本

运行方式：
    python example.py

注意：
    需要先下载 Qwen3-0.6B 模型到 ~/huggingface/Qwen3-0.6B/
"""

import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    """
    主函数：演示 NanoVLLM 的基本使用
    """
    # 模型路径（需要修改为你的模型路径）
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")

    # 加载 tokenizer（用于聊天模板）
    tokenizer = AutoTokenizer.from_pretrained(path)

    # 初始化 LLM
    # enforce_eager=True: 禁用 CUDA Graph，调试时使用
    # tensor_parallel_size=1: 单 GPU 推理
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    # 设置采样参数
    # temperature=0.6: 中等随机性
    # max_tokens=256: 最多生成 256 个 token
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

    # 准备用户输入
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]

    # 使用聊天模板格式化 prompt
    # 这会将用户输入转换为模型期望的格式
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]

    # 批量生成
    outputs = llm.generate(prompts, sampling_params)

    # 打印结果
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
