import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context


class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y


class ParallelLMHead(VocabParallelEmbedding):
    """
    并行的语言模型输出头

    继承自 VocabParallelEmbedding，将隐藏状态映射到词汇表空间的 logits。

    与嵌入层的区别：
    1. 使用 linear 而不是 embedding（权重转置）
    2. 只在 prefill 时取每个序列的最后一个 token
    3. 使用 gather 而不是 all_reduce 收集结果（只在 rank 0 合并）

    Note:
        不支持 bias，LLM 的 lm_head 通常没有 bias
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        """
        初始化语言模型输出头

        Args:
            num_embeddings: 词汇表大小
            embedding_dim: 隐藏层维度
            bias: 是否使用偏置（不支持，必须为 False）
        """
        assert not bias  # 不支持 bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        """
        前向传播：将隐藏状态转换为 logits

        Args:
            x: 隐藏状态，形状 [total_tokens, hidden_size]

        Returns:
            logits: 词表上的 logits，形状 [num_seqs, vocab_size]
                    只在 rank 0 返回完整结果，其他 rank 返回 None
        """
        context = get_context()
        if context.is_prefill:
            # Prefill 模式：只取每个序列的最后一个 token
            # cu_seqlens_q[1:] - 1 得到每个序列最后一个 token 的索引
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        # 线性变换：x @ weight.T
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            # 收集所有分片的 logits 到 rank 0
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            # 在 rank 0 上拼接所有分片
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
