"""
上下文管理模块
==============

管理推理过程中的全局上下文状态。

Context 类存储了当前推理步骤所需的元数据，
包括 prefill/decode 模式、序列长度、KV 缓存映射等。

这是一个全局单例，通过以下函数访问：
- set_context(): 设置新的上下文
- get_context(): 获取当前上下文
- reset_context(): 重置为默认状态

为什么使用全局上下文？
Flash Attention 需要额外的元数据（如序列长度、块表等），
将这些信息通过全局状态传递比修改函数签名更简洁。
"""

from dataclasses import dataclass
import torch


@dataclass
class Context:
    """
    推理上下文

    存储当前推理步骤的元数据，供 Attention 层使用。

    Attributes:
        is_prefill (bool): 是否为 prefill 阶段

        # Prefill 阶段使用的属性：
        cu_seqlens_q (torch.Tensor): Query 的累积序列长度
            形状 [batch_size + 1]，用于 flash_attn_varlen_func
        cu_seqlens_k (torch.Tensor): Key 的累积序列长度
            当有前缀缓存时与 cu_seqlens_q 不同
        max_seqlen_q (int): Query 的最大序列长度
        max_seqlen_k (int): Key 的最大序列长度

        # Decode 阶段使用的属性：
        context_lens (torch.Tensor): 每个序列的上下文长度
            形状 [batch_size]

        # 两个阶段都使用的属性：
        slot_mapping (torch.Tensor): Token 到 KV 缓存槽位的映射
            形状 [num_tokens]
        block_tables (torch.Tensor): 块表
            形状 [batch_size, max_num_blocks]
    """
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

# 全局上下文实例
_CONTEXT = Context()

def get_context():
    """
    获取当前推理上下文

    Returns:
        Context: 当前的上下文对象
    """
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    """
    设置新的推理上下文

    Args:
        is_prefill: 是否为 prefill 阶段
        cu_seqlens_q: Query 累积序列长度（prefill）
        cu_seqlens_k: Key 累积序列长度（prefill）
        max_seqlen_q: Query 最大序列长度
        max_seqlen_k: Key 最大序列长度
        slot_mapping: KV 缓存槽位映射
        context_lens: 上下文长度（decode）
        block_tables: 块表
    """
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    """
    重置上下文为默认状态

    在每个推理步骤结束后调用，清理临时状态。
    """
    global _CONTEXT
    _CONTEXT = Context()
