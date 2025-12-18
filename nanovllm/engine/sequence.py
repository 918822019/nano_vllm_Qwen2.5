"""
序列管理模块
============

定义了推理过程中序列的数据结构和状态管理。

Sequence 类是推理引擎的基本单位，每个 Sequence 代表一个推理请求。
它包含了输入 token、生成的 token、KV 缓存块表等信息。
"""

from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """
    序列状态枚举

    定义了序列在调度系统中的三种状态：
    - WAITING: 等待处理（在等待队列中）
    - RUNNING: 正在运行（已分配资源，正在生成）
    - FINISHED: 已完成（生成结束，可以返回结果）
    """
    WAITING = auto()   # 等待 prefill
    RUNNING = auto()   # 正在 decode
    FINISHED = auto()  # 已完成


class Sequence:
    """
    推理序列类

    表示一个推理请求，包含输入、输出和状态信息。

    核心概念：
    - prompt tokens: 用户输入的 token 序列
    - completion tokens: 模型生成的 token 序列
    - block table: 该序列使用的 KV 缓存块 ID 列表
    - cached tokens: 命中前缀缓存的 token 数量

    Attributes:
        block_size (int): KV 缓存块大小，类级别常量
        counter (count): 全局序列 ID 计数器
        seq_id (int): 唯一序列标识符
        status (SequenceStatus): 当前状态
        token_ids (list[int]): 完整的 token 序列（prompt + completion）
        last_token (int): 最后一个 token（用于 decode 阶段）
        num_tokens (int): 当前总 token 数
        num_prompt_tokens (int): prompt 的 token 数
        num_cached_tokens (int): 前缀缓存命中的 token 数
        block_table (list[int]): 分配的 KV 缓存块 ID 列表
        temperature (float): 采样温度
        max_tokens (int): 最大生成 token 数
        ignore_eos (bool): 是否忽略 EOS
    """

    # 类级别常量：KV 缓存块大小
    block_size = 256
    # 全局序列 ID 计数器，确保每个序列有唯一 ID
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        """
        初始化序列

        Args:
            token_ids: 输入的 prompt token 列表
            sampling_params: 采样参数
        """
        # 分配唯一的序列 ID
        self.seq_id = next(Sequence.counter)
        # 初始状态为等待
        self.status = SequenceStatus.WAITING
        # 复制 token 列表，避免外部修改影响
        self.token_ids = copy(token_ids)
        # 记录最后一个 token（decode 阶段使用）
        self.last_token = token_ids[-1]
        # 当前总 token 数
        self.num_tokens = len(self.token_ids)
        # prompt token 数（不变）
        self.num_prompt_tokens = len(token_ids)
        # 前缀缓存命中的 token 数
        self.num_cached_tokens = 0
        # KV 缓存块表（存储块 ID）
        self.block_table = []
        # 采样参数
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        """返回当前序列总长度"""
        return self.num_tokens

    def __getitem__(self, key):
        """支持索引和切片访问 token"""
        return self.token_ids[key]

    @property
    def is_finished(self):
        """检查序列是否已完成"""
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        """返回已生成的 completion token 数"""
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        """返回 prompt token 列表"""
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        """返回生成的 completion token 列表"""
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        """
        返回前缀缓存命中的块数

        只有完整的块才算命中，不完整的块需要重新计算
        """
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        """
        返回当前序列需要的总块数

        使用向上取整：(n + block_size - 1) // block_size
        """
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        """
        返回最后一个块中的 token 数

        用于确定写入 KV 缓存的位置
        """
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        """
        获取第 i 个块的 token 列表

        Args:
            i: 块索引（从 0 开始）

        Returns:
            该块包含的 token 列表
        """
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        """
        追加新生成的 token

        Args:
            token_id: 新生成的 token ID
        """
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        """
        序列化状态（用于进程间通信）

        为了减少数据传输量：
        - 如果还没有生成 token，传输完整的 token_ids
        - 如果已经开始生成，只传输 last_token（其他信息不需要）

        Returns:
            序列化的状态元组
        """
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)

    def __setstate__(self, state):
        """
        反序列化状态

        从序列化数据恢复序列状态

        Args:
            state: 序列化的状态元组
        """
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]
