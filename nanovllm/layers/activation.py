"""
激活函数模块
============

定义模型中使用的激活函数层。

SiLU (Sigmoid Linear Unit) 也称为 Swish，公式为：
    SiLU(x) = x * sigmoid(x)

这里实现的是 SiLU-and-Mul，用于 MLP 的 gate 机制：
    output = SiLU(gate) * up
其中 gate 和 up 是输入的两部分，通过 chunk 分割获得。
"""

import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):
    """
    SiLU 激活函数与乘法的组合

    这是 LLaMA/Qwen 等模型 MLP 中使用的激活层。
    输入是 gate_proj 和 up_proj 的拼接结果，
    输出是 SiLU(gate) * up。

    公式:
        x = [gate, up]  # 沿最后一维拼接
        output = SiLU(gate) * up

    其中 SiLU(x) = x * sigmoid(x)

    Note:
        使用 @torch.compile 装饰器加速编译
    """

    def __init__(self):
        """初始化 SiluAndMul 层"""
        super().__init__()

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量，形状 [..., 2 * hidden_size]
               包含 gate 和 up 两部分的拼接

        Returns:
            输出张量，形状 [..., hidden_size]
        """
        # 将输入沿最后一维分成两半：gate 和 up
        x, y = x.chunk(2, -1)
        # 返回 SiLU(gate) * up
        return F.silu(x) * y
