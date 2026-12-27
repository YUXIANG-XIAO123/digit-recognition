"""全局配置常量：随机种子、输入尺寸、默认超参、增强幅度与模型注册名。

本模块只依赖标准库与 NumPy，导入时不加载 TensorFlow，保证 GUI 与单测导入迅速。
"""
from __future__ import annotations

import os
import random

import numpy as np

# ---------------------------------------------------------------- 可复现性
SEED = 42  # 全局随机种子（Python / NumPy / TensorFlow 共用）

# ---------------------------------------------------------------- 数据与输入
IMAGE_SIZE = 28  # MNIST 输入边长（像素）
NUM_CLASSES = 10  # 类别数：数字 0~9

# ---------------------------------------------------------------- 训练默认超参
DEFAULT_BATCH_SIZE = 128
DEFAULT_EPOCHS = 10
VALIDATION_SPLIT = 0.1  # 从训练集分层划出 10% 作为验证集（每类 600 条）

# ---------------------------------------------------------------- 轻量数据增强幅度
AUGMENT_SHIFT = 2  # 随机平移的最大像素数（±2 像素）
AUGMENT_ROTATION_DEG = 10.0  # 随机旋转的最大角度（±10°）

# ---------------------------------------------------------------- 模型注册名
# 后续 M2 的模型工厂（models/registry.py）按这些名称构建模型，此处先集中定义避免魔法字符串
MODEL_NAMES = ("mlp", "lenet5", "cnn", "minivgg", "miniresnet")
DEFAULT_MODEL = "cnn"


def set_seed(seed: int = SEED) -> None:
    """固定 Python / NumPy / TensorFlow 的随机种子，保证数据划分、增强与训练可复现。

    TensorFlow 未安装时只设置 Python 与 NumPy 的种子（预处理/数据模块本身不依赖 TF）。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
    except ImportError:
        return
    # Keras 3 提供的统一入口：同时设置 Python random、NumPy 与 tf.random 的种子
    tf.keras.utils.set_random_seed(seed)
