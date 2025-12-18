from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """
    旋转位置编码层

    预计算所有位置的 cos 和 sin 值，推理时直接查表。

    Attributes:
        head_size (int): 每个头的维度
        cos_sin_cache (torch.Tensor): 预计算的 cos 和 sin 值缓存
            形状 [max_position, 1, head_dim]
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        """
        初始化旋转位置编码

        Args:
            head_size: 每个头的维度
            rotary_dim: 旋转编码的维度（通常等于 head_size）
            max_position_embeddings: 最大位置数
            base: RoPE 的基数（控制频率）
        """
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size  # 本实现要求完整旋转

        # 计算逆频率: theta_i = base^(-2i/d)
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        # 生成位置序列
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        # 外积得到每个位置每个维度的角度
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        # 计算 cos 和 sin
        cos = freqs.cos()
        sin = freqs.sin()
        # 缓存 [max_pos, head_dim]，增加一个维度以便广播
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        应用旋转位置编码

        Args:
            positions: 位置索引，形状 [N]
            query: 查询张量，形状 [N, num_heads, head_dim]
            key: 键张量，形状 [N, num_kv_heads, head_dim]

        Returns:
            (query, key): 应用 RoPE 后的查询和键
        """
        # 从缓存中获取对应位置的 cos 和 sin
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        # 应用旋转
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | None = None,
):
    """
    获取或创建 RoPE 实例（带缓存）

    使用 lru_cache 确保相同参数只创建一个实例。

    Args:
        head_size: 头维度
        rotary_dim: 旋转维度
        max_position: 最大位置
        base: RoPE 基数
        rope_scaling: 缩放配置（暂不支持）

    Returns:
        RotaryEmbedding 实例
    """
    assert rope_scaling is None  # 暂不支持 rope scaling
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
