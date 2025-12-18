import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        """
        初始化 RMSNorm 层

        Args:
            hidden_size: 隐藏层维度
            eps: 数值稳定性的小常数
        """
        super().__init__()
        self.eps = eps
        # 可学习的缩放参数，初始化为 1
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        普通 RMSNorm 前向传播

        Args:
            x: 输入张量，形状 [..., hidden_size]

        Returns:
            归一化后的张量，形状与输入相同
        """
        # 保存原始数据类型，转为 float 计算
        orig_dtype = x.dtype
        x = x.float()
        # 计算均方值
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # 归一化：x / sqrt(var + eps)，使用原地操作节省内存
        x.mul_(torch.rsqrt(var + self.eps))
        # 转回原始数据类型并应用缩放
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        带残差加法的 RMSNorm 前向传播

        先计算 x + residual，再做 RMSNorm。
        同时返回加法后的结果作为新的残差。

        这种模式用于 Transformer 的 Pre-Norm 架构

        Args:
            x: 输入张量
            residual: 残差张量

        Returns:
            (normalized, new_residual): 归一化结果和新残差
        """
        orig_dtype = x.dtype
        # 残差加法（原地操作）
        x = x.float().add_(residual.float())
        # 保存加法后的结果作为新残差
        residual = x.to(orig_dtype)
        # RMSNorm
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        根据是否提供残差，选择不同的计算模式。

        Args:
            x: 输入张量
            residual: 可选的残差张量

        Returns:
            - 如果 residual 为 None：返回归一化结果
            - 如果提供 residual：返回 (归一化结果, 新残差) 元组
        """
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
