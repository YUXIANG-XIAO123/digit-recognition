"""MiniVGG：适配 28×28 输入的小尺寸 VGG 风格网络（连续 3×3 小卷积堆叠 + 全局平均池化）。

结构（输入 28×28×1 → 输出 10 类 softmax 概率）：
    Block1: Conv3×3(32) → BN → ReLU → Conv3×3(32) → BN → ReLU → MaxPool(2) → Dropout(0.25)  # 28×28 → 14×14
    Block2: Conv3×3(64) → BN → ReLU → Conv3×3(64) → BN → ReLU → MaxPool(2) → Dropout(0.25)  # 14×14 → 7×7
    Block3: Conv3×3(128) → BN → ReLU → Conv3×3(128) → BN → ReLU                             # 7×7，不池化
    GlobalAveragePooling2D(128) → Dense(128, relu) → Dropout(0.4) → Dense(10, softmax)

设计理由：
- 沿用 VGG “多个 3×3 小卷积代替大卷积核”的思想：通道数 32 → 64 → 128 逐级翻倍、空间尺寸逐级减半，
  在 MNIST 这种小图上既保留足够分辨率，又逐步提取更抽象的笔画组合特征；
- 每个卷积后统一 BatchNormalization + ReLU + He 初始化，保证 6 层卷积堆叠能稳定收敛；
- 第三段不再池化，而用 GlobalAveragePooling2D 把 7×7×128 压成 128 维向量：
  相比 Flatten + 大 Dense，GAP 没有位置相关的巨量参数，整个模型参数量约 0.31M（远小于 1M），
  同时天然降低过拟合风险；
- 分类头 Dense(128) + Dropout(0.4) 后接 softmax，与 CNN 的分类头宽度一致，便于公平对比。
"""
from __future__ import annotations

from tensorflow import keras


def _conv_bn_relu(x, filters: int, name: str):
    """Conv3×3(same) → BatchNormalization → ReLU（卷积不设 bias，偏置由 BN 的 beta 承担）。"""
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


def _vgg_block(x, filters: int, name: str, pool: bool = True):
    """VGG 块：两层 3×3 卷积（Conv-BN-ReLU ×2）→ 可选 MaxPool → Dropout(0.25)。"""
    x = _conv_bn_relu(x, filters, f"{name}_c1")
    x = _conv_bn_relu(x, filters, f"{name}_c2")
    if pool:
        x = keras.layers.MaxPooling2D(pool_size=2, name=f"{name}_pool")(x)
        x = keras.layers.Dropout(0.25, name=f"{name}_drop")(x)
    return x


def build_minivgg() -> keras.Model:
    """构建 MiniVGG（未编译），输入 (28, 28, 1)，输出 (10,) softmax 概率。"""
    inputs = keras.Input(shape=(28, 28, 1), name="image")

    # Block1：28×28 → 14×14，32 通道
    x = _vgg_block(inputs, 32, "b1", pool=True)
    # Block2：14×14 → 7×7，64 通道
    x = _vgg_block(x, 64, "b2", pool=True)
    # Block3：保持 7×7，不池化，128 通道，随后直接全局平均池化
    x = _vgg_block(x, 128, "b3", pool=False)

    # 全局平均池化：7×7×128 → 128 维向量（每个通道取空间平均）
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    # 分类头：128 → 128，ReLU + Dropout(0.4) 抑制过拟合
    x = keras.layers.Dense(128, activation="relu", kernel_initializer="he_normal", name="fc1")(x)
    x = keras.layers.Dropout(0.4, name="fc1_drop")(x)
    # 输出层：10 类概率
    outputs = keras.layers.Dense(10, activation="softmax", name="probs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="minivgg")
