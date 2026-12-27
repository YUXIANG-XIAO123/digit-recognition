"""改进版 LeNet-5（与原作业结构一致）：适配 28×28 输入的经典卷积网络对照组。

结构（输入 28×28×1 → 输出 10 类 softmax 概率）：
    Conv2D(6, 5×5, tanh, padding="same")   → 28×28×6
    AveragePooling2D(2)                    → 14×14×6
    Conv2D(16, 5×5, tanh, padding="same")  → 14×14×16
    AveragePooling2D(2)                    → 7×7×16
    Conv2D(120, 3×3, tanh, padding="valid")→ 5×5×120   （不补边，特征图 7×7 → 5×5）
    Flatten                                → 3000
    Dense(84, tanh)                        → 84
    Dense(10, softmax)                     → 10

设计理由：
- 沿用 LeNet-5 的经典配方：tanh 激活 + 平均池化 + 小通道数（6 / 16 / 120），与原作业的“改进 LeNet-5”一致；
  为适配 28×28 输入，前两层卷积用 same 补边、末层用 3×3 valid 卷积（保留 5×5 特征图再接 120 通道）；
- 网络不含 BatchNorm / Dropout（训练时的轻量数据增强由 train.py 统一施加），
  代表“经典 CNN”的准确率与复杂度水平，参数量约 27.3 万，是五个模型中最小的；
- 其余训练超参与其它模型完全一致，便于公平对比不同结构对准确率与计算量的影响。
"""
from __future__ import annotations

from tensorflow import keras


def build_lenet5() -> keras.Model:
    """构建改进版 LeNet-5（未编译），输入 (28, 28, 1)，输出 (10,) softmax 概率。"""
    inputs = keras.Input(shape=(28, 28, 1), name="image")

    # C1：6 个 5×5 卷积核，same 补边保持 28×28（经典 LeNet-5 用 tanh 激活）
    x = keras.layers.Conv2D(6, kernel_size=5, padding="same", activation="tanh", name="c1")(inputs)
    # S2：2×2 平均池化，28×28 → 14×14
    x = keras.layers.AveragePooling2D(pool_size=2, name="s2")(x)
    # C3：16 个 5×5 卷积核，14×14×16
    x = keras.layers.Conv2D(16, kernel_size=5, padding="same", activation="tanh", name="c3")(x)
    # S4：2×2 平均池化，14×14 → 7×7
    x = keras.layers.AveragePooling2D(pool_size=2, name="s4")(x)
    # C5：120 个 3×3 卷积核（valid），7×7 → 5×5
    x = keras.layers.Conv2D(120, kernel_size=3, padding="valid", activation="tanh", name="c5")(x)
    # 展平：5×5×120 = 3000 维
    x = keras.layers.Flatten(name="flatten")(x)
    # F6：84 维全连接（经典 LeNet-5 的隐藏层宽度）
    x = keras.layers.Dense(84, activation="tanh", name="f6")(x)
    # 输出层：10 类概率
    outputs = keras.layers.Dense(10, activation="softmax", name="probs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="lenet5")
