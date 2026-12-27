"""改进版 CNN（精度优先的主力模型）：Conv-BN-ReLU 堆叠 + 池化 + 全连接分类头。

结构（输入 28×28×1 → 输出 10 类 softmax 概率）：
    Block1: Conv3×3(32) → BN → ReLU → Conv3×3(32) → BN → ReLU → MaxPool(2) → Dropout(0.25)    # 28×28 → 14×14
    Block2: Conv3×3(64) → BN → ReLU → Conv3×3(64) → BN → ReLU → MaxPool(2) → Dropout(0.25)    # 14×14 → 7×7
    Block3: Conv3×3(128) → BN → ReLU → Conv3×3(128) → BN → ReLU → MaxPool(2) → Dropout(0.25)  # 7×7 → 3×3
    Flatten(3×3×128 = 1152) → Dense(128, 无偏置) → BN → ReLU → Dropout(0.4) → Dense(10, softmax)

设计理由：
- 每个卷积后接 BatchNormalization：把每层输入拉回稳定分布，允许用 1e-3 的学习率快速收敛，
  这是把测试准确率从约 99.0% 推到 99.5%+ 的关键；
- 每个空间尺度堆叠两层 3×3 卷积：两层 3×3 的感受野等价于一层 5×5，但参数更少、非线性更强；
- 卷积不设 bias（use_bias=False）：BN 的 beta 已承担偏置作用，省掉冗余参数（权重用 He 初始化适配 ReLU）；
- 池化后 Dropout(0.25) 抑制对特定像素位置的过拟合；训练时 train.py 还会叠加 ±2px 平移 / ±10° 旋转增强，
  让模型对手绘笔画的轻微歪斜、偏移更鲁棒；
- 分类头用 Flatten 保留 3×3 空间位置信息，再接 128 维全连接 + BN + 高比例 Dropout(0.4)，
  参数量约 43.7 万，在 CPU 上训练与推理都很轻。
"""
from __future__ import annotations

from tensorflow import keras


def _conv_bn_relu(x, filters: int, name: str):
    """Conv3×3(same) → BatchNormalization → ReLU 的复合单元（卷积不设 bias）。"""
    x = keras.layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv",
    )(x)
    x = keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return keras.layers.ReLU(name=f"{name}_relu")(x)


def build_cnn() -> keras.Model:
    """构建精度优先的改进 CNN（未编译），输入 (28, 28, 1)，输出 (10,) softmax 概率。"""
    inputs = keras.Input(shape=(28, 28, 1), name="image")

    # ---- Block1：28×28，32 通道，两次 3×3 卷积后池化到 14×14
    x = _conv_bn_relu(inputs, 32, "b1_c1")
    x = _conv_bn_relu(x, 32, "b1_c2")
    x = keras.layers.MaxPooling2D(pool_size=2, name="b1_pool")(x)
    x = keras.layers.Dropout(0.25, name="b1_drop")(x)

    # ---- Block2：14×14，64 通道，两次 3×3 卷积后池化到 7×7
    x = _conv_bn_relu(x, 64, "b2_c1")
    x = _conv_bn_relu(x, 64, "b2_c2")
    x = keras.layers.MaxPooling2D(pool_size=2, name="b2_pool")(x)
    x = keras.layers.Dropout(0.25, name="b2_drop")(x)

    # ---- Block3：7×7，128 通道，两次 3×3 卷积后池化到 3×3
    x = _conv_bn_relu(x, 128, "b3_c1")
    x = _conv_bn_relu(x, 128, "b3_c2")
    x = keras.layers.MaxPooling2D(pool_size=2, name="b3_pool")(x)
    x = keras.layers.Dropout(0.25, name="b3_drop")(x)

    # ---- 分类头：Flatten(1152) → Dense(128) → BN → ReLU → Dropout(0.4) → softmax(10)
    x = keras.layers.Flatten(name="flatten")(x)
    x = keras.layers.Dense(128, use_bias=False, kernel_initializer="he_normal", name="fc1")(x)
    x = keras.layers.BatchNormalization(name="fc1_bn")(x)
    x = keras.layers.ReLU(name="fc1_relu")(x)
    x = keras.layers.Dropout(0.4, name="fc1_drop")(x)
    outputs = keras.layers.Dense(10, activation="softmax", name="probs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="cnn")
