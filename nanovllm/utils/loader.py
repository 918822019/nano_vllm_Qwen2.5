"""
模型权重加载模块
================

从 HuggingFace 格式的模型文件加载权重到 NanoVLLM 模型。

关键功能：
1. 支持 safetensors 格式
2. 处理权重名称映射（合并层拆分加载）
3. 调用自定义 weight_loader（支持张量并行）

权重加载流程：
1. 遍历模型目录下的所有 .safetensors 文件
2. 对于每个权重，检查是否需要映射（packed_modules_mapping）
3. 调用对应参数的 weight_loader 方法加载权重

映射示例（Qwen3）：
- q_proj, k_proj, v_proj -> qkv_proj
- gate_proj, up_proj -> gate_up_proj
"""

import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    """
    默认权重加载器

    直接将权重复制到参数。用于没有自定义 weight_loader 的参数。

    Args:
        param: 目标参数
        loaded_weight: 要加载的权重
    """
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    """
    从目录加载模型权重

    支持 HuggingFace 格式的 safetensors 权重文件。
    自动处理权重名称映射和张量并行切分。

    Args:
        model: 要加载权重的模型实例
        path: 模型权重目录路径

    加载流程：
    1. 获取模型的 packed_modules_mapping（如果有）
    2. 遍历目录下的 .safetensors 文件
    3. 对于每个权重：
       a. 检查是否在 packed_modules_mapping 中
       b. 如果是，转换权重名称并传递分片 ID
       c. 获取参数的 weight_loader 方法
       d. 调用 weight_loader 加载权重

    Example:
        对于 Qwen3 模型：
        - 权重 "model.layers.0.self_attn.q_proj.weight"
        - 映射为 "model.layers.0.self_attn.qkv_proj.weight"
        - 调用 qkv_proj 的 weight_loader(param, weight, "q")
    """
    # 获取合并模块的映射关系
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})

    # 遍历所有 safetensors 文件
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                # 检查权重是否需要映射（属于合并的模块）
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 需要映射：获取目标模块名和分片 ID
                        v, shard_id = packed_modules_mapping[k]
                        # 替换权重名称
                        param_name = weight_name.replace(k, v)
                        # 获取参数
                        param = model.get_parameter(param_name)
                        # 获取自定义 weight_loader
                        weight_loader = getattr(param, "weight_loader")
                        # 加载权重（传递分片 ID）
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    # 不需要映射：直接加载
                    param = model.get_parameter(weight_name)
                    # 获取 weight_loader（如果有）或使用默认
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
