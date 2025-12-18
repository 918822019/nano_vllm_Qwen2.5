"""
注意力机制模块
==============

实现 PagedAttention 和 Flash Attention 的集成。

核心组件：
1. store_kvcache_kernel: Triton kernel，将 KV 写入分页缓存
2. Attention: 注意力层，支持 prefill 和 decode 两种模式

PagedAttention 工作原理：
- KV 缓存被分割成固定大小的块（block）
- 每个序列有一个块表（block_table）记录其使用的块 ID
- slot_mapping 将 token 位置映射到块内的物理位置

Prefill vs Decode：
- Prefill：处理完整序列，使用 flash_attn_varlen_func
- Decode：每个序列只处理一个 token，使用 flash_attn_with_kvcache
"""

import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    """
    Triton kernel: 将 Key 和 Value 存储到分页 KV 缓存

    这是一个并行 kernel，每个程序实例处理一个 token 的 KV。

    Args:
        key_ptr: Key 张量的指针
        key_stride: Key 张量第 0 维的步长
        value_ptr: Value 张量的指针
        value_stride: Value 张量第 0 维的步长
        k_cache_ptr: K 缓存的指针
        v_cache_ptr: V 缓存的指针
        slot_mapping_ptr: slot 映射表的指针
        D: 每个 token 的 KV 维度（num_heads * head_dim）

    工作流程：
    1. 获取当前线程处理的 token 索引 (idx)
    2. 从 slot_mapping 读取该 token 的目标槽位 (slot)
    3. 如果 slot == -1，跳过（用于 padding）
    4. 从输入读取 key 和 value
    5. 写入到 KV 缓存的对应位置
    """
    # 获取当前程序实例的索引（对应一个 token）
    idx = tl.program_id(0)

    # 读取该 token 的目标槽位
    slot = tl.load(slot_mapping_ptr + idx)

    # -1 表示无效槽位，跳过
    if slot == -1: return

    # 计算 key 和 value 在输入张量中的偏移
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)

    # 读取 key 和 value
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)

    # 计算在缓存中的偏移并写入
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """
    将 Key 和 Value 存储到分页 KV 缓存（Triton kernel 的包装函数）

    Args:
        key: Key 张量，形状 [N, num_heads, head_dim]
        value: Value 张量，形状 [N, num_heads, head_dim]
        k_cache: K 缓存张量
        v_cache: V 缓存张量
        slot_mapping: 槽位映射，形状 [N]

    Note:
        N 是当前批次的 token 数量
        slot_mapping[i] 表示第 i 个 token 应存储到缓存的哪个位置
    """
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim  # 总维度

    # 验证张量内存布局
    assert key.stride(-1) == 1 and value.stride(-1) == 1  # 最后一维连续
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N

    # 启动 Triton kernel，每个 token 一个线程
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):
    """
    注意力层（支持 PagedAttention）

    该层实现了高效的多头注意力计算，支持：
    - Prefill 模式：处理完整的 prompt
    - Decode 模式：处理单个新 token
    - 前缀缓存：复用之前计算的 KV
    - 分组查询注意力（GQA）：num_kv_heads < num_heads

    Attributes:
        num_heads (int): 注意力头数
        head_dim (int): 每个头的维度
        scale (float): 注意力缩放因子（通常为 1/sqrt(head_dim)）
        num_kv_heads (int): KV 头数（用于 GQA）
        k_cache: K 缓存张量（由 ModelRunner 设置）
        v_cache: V 缓存张量（由 ModelRunner 设置）
    """

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        """
        初始化注意力层

        Args:
            num_heads: 查询头数
            head_dim: 每个头的维度
            scale: 注意力分数的缩放因子
            num_kv_heads: KV 头数（用于 GQA，通常 <= num_heads）
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # KV 缓存由 ModelRunner 在初始化时设置
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """
        注意力层前向传播

        根据当前阶段（prefill/decode）和是否有前缀缓存，
        选择不同的计算路径。

        Args:
            q: Query 张量，形状 [N, num_heads, head_dim]
            k: Key 张量，形状 [N, num_kv_heads, head_dim]
            v: Value 张量，形状 [N, num_kv_heads, head_dim]

        Returns:
            o: 注意力输出，形状 [N, num_heads, head_dim]（prefill）
               或 [batch_size, 1, num_heads, head_dim]（decode）

        Note:
            - Prefill 模式使用 flash_attn_varlen_func 处理变长序列
            - Decode 模式使用 flash_attn_with_kvcache 高效处理单 token
        """
        # 获取当前执行上下文
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        # 将新计算的 KV 写入缓存
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            # Prefill 模式
            if context.block_tables is not None:
                # 有前缀缓存：从缓存读取 KV（而不是使用刚计算的）
                k, v = k_cache, v_cache
            # 使用 Flash Attention 的变长接口
            # 这个接口支持批次内不同长度的序列
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:
            # Decode 模式：每个序列只处理一个新 token
            # 使用专门优化的 KV 缓存接口
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
