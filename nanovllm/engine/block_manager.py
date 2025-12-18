"""
KV 缓存块管理器模块
===================

实现 PagedAttention 的核心内存管理逻辑。

关键概念：
- Block（块）: KV 缓存的基本分配单位，每个块存储固定数量 token 的 KV 缓存
- Block Table（块表）: 每个序列维护的块 ID 列表，类似页表
- Prefix Caching（前缀缓存）: 相同 token 序列的块可以复用

PagedAttention 的优势：
1. 避免连续内存分配，减少内存碎片
2. 动态分配，按需增长
3. 支持前缀缓存，相同前缀的请求可以复用 KV 缓存

Block 状态管理：
- 空闲块放在 free_block_ids 队列中
- 使用中的块在 used_block_ids 集合中
- ref_count 记录引用计数，支持共享
- hash 用于前缀缓存匹配
"""

from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    """
    KV 缓存块

    表示一个固定大小的 KV 缓存存储单元。

    Attributes:
        block_id (int): 块的唯一标识符
        ref_count (int): 引用计数，用于共享块的管理
        hash (int): 块内容的哈希值，用于前缀缓存匹配
            -1 表示块不完整或内容未确定
        token_ids (list[int]): 块中存储的 token ID 列表
            用于前缀缓存时验证内容匹配
    """

    def __init__(self, block_id):
        """
        初始化块

        Args:
            block_id: 块的唯一标识符
        """
        self.block_id = block_id
        self.ref_count = 0  # 引用计数，0 表示空闲
        self.hash = -1  # -1 表示无效哈希
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        """
        更新块的元数据

        当块被填满时调用，记录哈希值和 token 内容
        用于后续的前缀缓存匹配

        Args:
            hash: 块内容的哈希值
            token_ids: 块中的 token 列表
        """
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """
        重置块状态

        当块被重新分配时调用，清空元数据
        引用计数设为 1（新分配者持有引用）
        """
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """
    KV 缓存块管理器

    负责管理所有 KV 缓存块的分配、释放和前缀缓存。

    核心功能：
    1. 块分配与释放
    2. 前缀缓存匹配
    3. 引用计数管理

    数据结构：
    - blocks: 所有块的列表，通过 block_id 索引
    - hash_to_block_id: 哈希值到块 ID 的映射，用于前缀缓存
    - free_block_ids: 空闲块 ID 队列
    - used_block_ids: 使用中的块 ID 集合

    Attributes:
        block_size (int): 每个块的 token 容量
        blocks (list[Block]): 所有块对象
        hash_to_block_id (dict): 哈希到块 ID 的映射
        free_block_ids (deque): 空闲块队列
        used_block_ids (set): 使用中的块集合
    """

    def __init__(self, num_blocks: int, block_size: int):
        """
        初始化块管理器

        Args:
            num_blocks: 总块数
            block_size: 每块的 token 容量
        """
        self.block_size = block_size
        # 创建所有块对象
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 哈希到块 ID 的映射，用于前缀缓存查找
        self.hash_to_block_id: dict[int, int] = dict()
        # 空闲块队列（双端队列，支持高效的两端操作）
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 使用中的块集合
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        """
        计算 token 序列的哈希值

        使用 xxhash 进行快速哈希计算。
        哈希值包含前缀的哈希，形成链式结构，
        这样可以快速比较前缀是否相同。

        Args:
            token_ids: 当前块的 token 列表
            prefix: 前一个块的哈希值，-1 表示是第一个块

        Returns:
            int: 64 位哈希值
        """
        h = xxhash.xxh64()
        # 如果有前缀，先加入前缀的哈希
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        # 加入当前块的 token
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        """
        分配一个块（内部方法）

        将块从空闲状态转为使用状态

        Args:
            block_id: 要分配的块 ID

        Returns:
            Block: 分配的块对象
        """
        block = self.blocks[block_id]
        assert block.ref_count == 0  # 确保块是空闲的
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        """
        释放一个块（内部方法）

        将块从使用状态转为空闲状态

        Args:
            block_id: 要释放的块 ID
        """
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        """
        检查是否有足够的空闲块分配给序列

        Args:
            seq: 需要分配块的序列

        Returns:
            bool: True 如果有足够的块
        """
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        """
        为序列分配 KV 缓存块

        这是 prefill 阶段调用的核心方法。

        算法：
        1. 遍历序列需要的每个块
        2. 计算块的哈希值
        3. 尝试从前缀缓存中查找匹配的块
        4. 如果命中且内容匹配，复用块（增加引用计数）
        5. 否则分配新块

        Args:
            seq: 需要分配块的序列

        Note:
            分配后会更新 seq.block_table 和 seq.num_cached_tokens
        """
        assert not seq.block_table  # 确保序列还没有分配过
        h = -1  # 前缀哈希
        cache_miss = False  # 是否已经发生缓存未命中

        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            # 只有完整的块才计算哈希（可用于前缀缓存）
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1

            # 尝试从前缀缓存查找
            block_id = self.hash_to_block_id.get(h, -1)

            # 检查是否命中：哈希存在且内容匹配
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True

            if cache_miss:
                # 缓存未命中，分配新块
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                # 缓存命中，复用块
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    # 块已在使用中，增加引用计数
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # 块在空闲队列中但有有效哈希，重新激活
                    block = self._allocate_block(block_id)

            # 如果是完整块，更新其元数据（用于后续的前缀缓存）
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id

            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        """
        释放序列的所有 KV 缓存块

        按逆序释放块（从后往前），这样可以保持
        空闲队列中完整块的位置更靠前。

        Args:
            seq: 要释放块的序列
        """
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        """
        检查是否可以为序列追加新 token

        只有当序列跨入新块时才需要额外的空闲块。

        Args:
            seq: 要检查的序列

        Returns:
            bool: True 如果可以追加
        """
        # 如果当前 token 数对块大小取模为 1，说明刚进入新块，需要分配
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        """
        为新生成的 token 更新块状态

        这是 decode 阶段每生成一个 token 后调用的方法。

        三种情况：
        1. 序列刚进入新块（len(seq) % block_size == 1）
           - 上一个块刚填满，更新其哈希
           - 分配新块
        2. 序列刚填满当前块（len(seq) % block_size == 0）
           - 更新当前块的哈希
        3. 其他情况
           - 不需要特殊处理

        Args:
            seq: 刚生成新 token 的序列
        """
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]

        if len(seq) % self.block_size == 1:
            # 刚进入新块
            assert last_block.hash != -1  # 上一个块应该已经完整
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            # 刚填满当前块，更新其哈希以供前缀缓存使用
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            # 计算前缀：上一个块的哈希（如果有）
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            # 普通情况：块还没填满
            assert last_block.hash == -1
