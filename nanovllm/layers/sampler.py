"""
采样器模块
==========

实现从模型 logits 中采样 token 的逻辑。

采样策略：
使用 Gumbel-Max 技巧进行温度采样。

Gumbel-Max 技巧：
argmax(logits/T + Gumbel(0,1)) 等价于从 softmax(logits/T) 中采样。

优点：
- 可微分（用于训练）
- 数值稳定
- 计算高效
"""

import torch
from torch import nn


class Sampler(nn.Module):
    """
    Token 采样器

    从模型输出的 logits 中采样下一个 token。
    使用 Gumbel-Max 技巧实现温度采样。

    Gumbel-Max 技巧原理：
    设 G_i ~ Gumbel(0, 1)，则 argmax_i(log(p_i) + G_i) 服从 p 分布。

    等价于：argmax_i(logits_i/T - log(-log(U_i)))
    其中 U_i ~ Uniform(0, 1)

    代码中使用 exponential 分布简化：
    argmax_i(p_i / E_i) 其中 E_i ~ Exp(1)
    """

    def __init__(self):
        """初始化采样器"""
        super().__init__()

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        """
        从 logits 中采样 token

        Args:
            logits: 模型输出的 logits，形状 [batch_size, vocab_size]
            temperatures: 每个样本的温度，形状 [batch_size]

        Returns:
            采样的 token ID，形状 [batch_size]
        """
        # 应用温度缩放
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        # 计算概率分布
        probs = torch.softmax(logits, dim=-1)
        # Gumbel-Max 采样：argmax(p_i / E_i)，E_i ~ Exp(1)
        # exponential_(1) 生成指数分布随机数
        # clamp_min 防止除零
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
