"""
采样参数模块
============

定义文本生成时的采样策略参数。

采样参数控制模型生成文本时的随机性和停止条件。
不同的参数组合可以产生不同风格的输出。
"""

from dataclasses import dataclass


@dataclass
class SamplingParams:
    """
    文本生成的采样参数配置

    该类定义了控制模型输出的核心参数。通过调整这些参数，
    可以控制生成文本的创造性、长度和停止条件。

    Attributes:
        temperature (float): 采样温度，控制输出的随机性
            - 较低的值（如 0.1）使输出更确定、更集中
            - 较高的值（如 1.0）使输出更随机、更多样
            - 必须 > 0（不支持贪婪解码）
            默认值: 1.0

        max_tokens (int): 最大生成 token 数量
            生成的新 token 数量上限，达到后停止生成
            默认值: 64

        ignore_eos (bool): 是否忽略 EOS（结束符）token
            - False: 遇到 EOS 时停止生成
            - True: 忽略 EOS，继续生成直到达到 max_tokens
            默认值: False

    Examples:
        # 创造性写作（高随机性）
        creative = SamplingParams(temperature=1.0, max_tokens=512)

        # 较确定性的输出
        deterministic = SamplingParams(temperature=0.3, max_tokens=256)

    Note:
        本实现不支持贪婪解码（temperature=0），
        如需近似贪婪效果，可使用很小的温度值如 0.01
    """
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        """
        参数验证

        确保温度值大于一个很小的正数，因为本实现
        使用温度缩放的采样，不支持贪婪解码。
        """
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
