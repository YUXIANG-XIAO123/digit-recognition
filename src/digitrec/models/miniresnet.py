"""MiniResNet：带残差连接的轻量 ResNet（BasicBlock），适配 28×28 灰度图。

结构（输入 28×28×1 → 输出 10 类 softmax 概率）：
    Stem:    Conv3×3(32, same) → BN → ReLU                                       # 28×28×32
    Stage1:  2 × BasicBlock(32, stride=1)                                        # 28×28×32，恒等残差
    Stage2:  BasicBlock(64, stride=2, 1×1 投影残差) + BasicBlock(64, stride=1)   # 14×14×64
    Stage3:  BasicBlock(128, stride=2, 1×1 投影残差) + BasicBlock(128, stride=1) # 7×7×128
    Head:    GlobalAveragePooling2D → Dropout(0.3) → Dense(10, softmax)

BasicBlock（ResNet v1 的 post-activation 结构）：
    y = Conv3×3(filters, stride) → BN → ReLU → Conv3×3(filters, stride=1) → BN
    shortcut = x（形状一致时）或 Conv1×1(filters, stride) → BN（需要下采样/升通道时）
    out = ReLU(y + shortcut)

设计理由：
- 层数加深后靠残差 “y + shortcut” 把梯度直接回传到浅层，缓解深层网络的退化与梯度消失；
- 空间下采样（28 → 14 → 7）用 stride=2 的 3×3 卷积完成而非最大池化，
  残差分支用 stride=2 的 1×1 卷积投影，把通道数与空间尺寸对齐到主分支；
- 每个 stage 2 个 block、通道 32 → 64 → 128，参数量约 69.8 万（控制在 1M 以内），CPU 也可训练；
- 用全局平均池化替代大的全连接层，减少参数与过拟合；
- 全部用 Keras Functional API 显式连接每个张量，保证 Add 的残差张量形状严格一致。
"""
from __future__ import annotations

from tensorflow import keras


def _basic_block(x, filters: int, stride: int, projection: bool, name: str):
    """残差基本块：两层 3×3 卷积 + 恒等/1×1 投影捷径。

    参数
    ----
    x : KerasTensor，形状 (N, H, W, C_in)
    filters : 输出通道数
    stride : 第一个 3×3 卷积的步幅（下采样时为 2，其余为 1）
    projection : 捷径是否需要 1×1 卷积投影（通道数变化或 stride != 1 时必须为 True）
    """
    shortcut = x  # 恒等捷径：直接与主分支输出相加

    # 主分支：Conv3×3(stride) → BN → ReLU → Conv3×3(stride=1) → BN
    y = keras.layers.Conv2D(
        filters,
        kernel_size=3,
        strides=stride,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv1",
    )(x)
    y = keras.layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = keras.layers.ReLU(name=f"{name}_relu1")(y)
    y = keras.layers.Conv2D(
        filters,
        kernel_size=3,
        strides=1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv2",
    )(y)
    y = keras.layers.BatchNormalization(name=f"{name}_bn2")(y)

    if projection:
        # 投影捷径：1×1 卷积（stride 与主分支一致）+ BN，把通道数和空间尺寸对齐到主分支
        shortcut = keras.layers.Conv2D(
            filters,
            kernel_size=1,
            strides=stride,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
            name=f"{name}_proj_conv",
        )(x)
        shortcut = keras.layers.BatchNormalization(name=f"{name}_proj_bn")(shortcut)

    # 残差相加后再做 ReLU：主分支与捷径形状必须完全一致，否则 Add 会报错
    y = keras.layers.Add(name=f"{name}_add")([y, shortcut])
    return keras.layers.ReLU(name=f"{name}_out_relu")(y)


def build_miniresnet() -> keras.Model:
    """构建 MiniResNet（未编译），输入 (28, 28, 1)，输出 (10,) softmax 概率。"""
    inputs = keras.Input(shape=(28, 28, 1), name="image")

    # ---- Stem：3×3 卷积升到 32 通道，保持 28×28
    x = keras.layers.Conv2D(
        32, kernel_size=3, padding="same", use_bias=False, kernel_initializer="he_normal", name="stem_conv"
    )(inputs)
    x = keras.layers.BatchNormalization(name="stem_bn")(x)
    x = keras.layers.ReLU(name="stem_relu")(x)

    # ---- Stage1：28×28×32，两个恒等残差块（通道、尺寸均不变）
    x = _basic_block(x, 32, stride=1, projection=False, name="stage1_block1")
    x = _basic_block(x, 32, stride=1, projection=False, name="stage1_block2")

    # ---- Stage2：32 → 64 通道，28×28 → 14×14（stride=2 + 1×1 投影捷径）
    x = _basic_block(x, 64, stride=2, projection=True, name="stage2_block1")
    x = _basic_block(x, 64, stride=1, projection=False, name="stage2_block2")

    # ---- Stage3：64 → 128 通道，14×14 → 7×7（stride=2 + 1×1 投影捷径）
    x = _basic_block(x, 128, stride=2, projection=True, name="stage3_block1")
    x = _basic_block(x, 128, stride=1, projection=False, name="stage3_block2")

    # ---- Head：全局平均池化（7×7×128 → 128）→ Dropout(0.3) → 全连接 softmax
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(0.3, name="head_drop")(x)
    outputs = keras.layers.Dense(10, activation="softmax", name="probs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="miniresnet")
