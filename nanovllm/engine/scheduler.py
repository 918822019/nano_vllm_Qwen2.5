"""
调度器模块
==========

实现请求调度和批处理逻辑。

Scheduler 负责：
1. 管理等待队列和运行队列
2. 决定哪些序列进入下一个批次
3. 处理 prefill 和 decode 两个阶段的调度
4. 在资源不足时进行抢占（preemption）

调度策略：
- Prefill 优先：如果有等待的请求，优先处理 prefill
- 连续批处理：多个序列可以共同 decode
- 抢占机制：当资源不足时，暂停最新的序列
"""

from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    """
    请求调度器

    管理序列的生命周期，决定每一步处理哪些序列。

    核心数据结构：
    - waiting: 等待 prefill 的序列队列（FIFO）
    - running: 正在 decode 的序列队列
    - block_manager: KV 缓存块管理器

    调度逻辑：
    1. 如果 waiting 队列非空，尝试调度 prefill
    2. 否则从 running 队列调度 decode
    3. 资源不足时进行抢占

    Attributes:
        max_num_seqs (int): 单批次最大序列数
        max_num_batched_tokens (int): 单批次最大 token 数
        eos (int): 结束符 token ID
        block_manager (BlockManager): KV 缓存块管理器
        waiting (deque[Sequence]): 等待队列
        running (deque[Sequence]): 运行队列
    """

    def __init__(self, config: Config):
        """
        初始化调度器

        Args:
            config: 引擎配置
        """
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        # 创建 KV 缓存块管理器
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # 等待队列：存放待 prefill 的序列
        self.waiting: deque[Sequence] = deque()
        # 运行队列：存放正在 decode 的序列
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        """
        检查是否所有请求都已完成

        Returns:
            bool: 等待队列和运行队列都为空时返回 True
        """
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        """
        添加新序列到等待队列

        Args:
            seq: 要添加的序列
        """
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """
        调度下一批次要处理的序列

        调度策略：
        1. 首先尝试调度 prefill（处理等待队列中的序列）
        2. 如果没有可调度的 prefill，则调度 decode

        Returns:
            (scheduled_seqs, is_prefill): 调度的序列列表和是否为 prefill 阶段
        """
        # ===== Prefill 调度 =====
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0

        # 尝试从等待队列中调度序列进行 prefill
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]

            # 检查是否超过批处理 token 限制
            # 检查是否有足够的 KV 缓存块
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break

            num_seqs += 1
            # 为序列分配 KV 缓存块
            self.block_manager.allocate(seq)
            # 更新已批处理的 token 数（减去缓存命中的部分）
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            # 更新序列状态
            seq.status = SequenceStatus.RUNNING
            # 从等待队列移出
            self.waiting.popleft()
            # 加入运行队列
            self.running.append(seq)
            scheduled_seqs.append(seq)

        # 如果成功调度了 prefill 序列，返回
        if scheduled_seqs:
            return scheduled_seqs, True

        # ===== Decode 调度 =====
        # 没有可调度的 prefill，转为调度 decode
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()

            # 检查是否有足够的块来追加新 token
            while not self.block_manager.can_append(seq):
                # 资源不足，需要抢占
                if self.running:
                    # 抢占最后加入的序列（最新的）
                    self.preempt(self.running.pop())
                else:
                    # 没有可抢占的，只能抢占当前序列
                    self.preempt(seq)
                    break
            else:
                # 有足够资源，可以继续处理
                num_seqs += 1
                # 为新生成的 token 分配/更新块
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        # decode 阶段必须有序列可调度
        assert scheduled_seqs
        # 将调度的序列放回队首（保持顺序）
        self.running.extendleft(reversed(scheduled_seqs))

        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        """
        抢占序列（暂停并释放资源）

        当资源不足时，需要暂停一些序列释放 KV 缓存块。
        被抢占的序列会被放回等待队列的最前面，
        下次调度时优先处理。

        Args:
            seq: 要抢占的序列
        """
        # 将状态改回等待
        seq.status = SequenceStatus.WAITING
        # 释放 KV 缓存块
        self.block_manager.deallocate(seq)
        # 放入等待队列最前面
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        """
        后处理生成的 token

        将采样得到的 token 追加到序列，并检查是否完成。

        Args:
            seqs: 本轮处理的序列列表
            token_ids: 对应的生成 token 列表

        完成条件：
        1. 生成了 EOS token（且 ignore_eos=False）
        2. 达到了 max_tokens 限制
        """
        for seq, token_id in zip(seqs, token_ids):
            # 追加新 token
            seq.append_token(token_id)

            # 检查是否完成
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                # 释放 KV 缓存块
                self.block_manager.deallocate(seq)
                # 从运行队列移除
                self.running.remove(seq)
