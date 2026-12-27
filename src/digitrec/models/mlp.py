"""MLP 基线模型：展平后接两层全连接，结构与原作业一致，作为最弱的对比基线。

结构（输入 28×28×1 → 输出 10 类 softmax 概率）：
    Flatten(784)
    → Dense(512, relu) → Dropout(0.2)   # 第一隐藏层：像素级全局组合特征
    → Dense(256, relu) → Dropout(0.2)   # 第二隐藏层：压缩成 256 维表示
    → Dense(10, softmax)                # 输出 0~9 的概率分布

设计理由：
- 不做卷积，直接把 784 个像素展平送入全连接层，无法利用“相邻像素高度相关”这一空间先验；
  在 MNIST 上通常只能到约 97.5%~98.3% 的测试准确率，用来对照说明卷积结构的价值；
- 两层隐藏层 512 → 256 配合两次 Dropout(0.2) 抑制过拟合，参数量约 53.6 万，
  是五个模型中参数量最大的，但准确率最低——“参数多 ≠ 效果好”的直观例证；
- 保留原作业的层数与宽度，保证三个原有模型（MLP / 改进 LeNet-5 / CNN）的可比性。
"""
from __future__ import annotations

from tensorflow import keras


def build_mlp() -> keras.Model:
    """构建 MLP 基线模型（未编译），输入 (28, 28, 1)，输出 (10,) softmax 概率。"""
    inputs = keras.Input(shape=(28, 28, 1), name="image")

    # 28×28×1 → 784 维向量，丢失二维空间结构
    x = keras.layers.Flatten(name="flatten")(inputs)
    # 第一隐藏层：784 → 512，ReLU 激活 + Dropout 抑制共适应
    x = keras.layers.Dense(512, activation="relu", name="fc1")(x)
    x = keras.layers.Dropout(0.2, name="drop1")(x)
    # 第二隐藏层：512 → 256
    x = keras.layers.Dense(256, activation="relu", name="fc2")(x)
    x = keras.layers.Dropout(0.2, name="drop2")(x)
    # 输出层：256 → 10 类概率
    outputs = keras.layers.Dense(10, activation="softmax", name="probs")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="mlp")
