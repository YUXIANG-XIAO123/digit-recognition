"""模型注册表：模型名 → 构建函数 / 元信息，供训练、评估、推理与 GUI 统一查询。

约定：
- 注册键与 ``config.MODEL_NAMES`` 完全一致（mlp / lenet5 / cnn / minivgg / miniresnet）；
- ``build_model(name)`` 返回**未编译**的 ``keras.Model``，输入 ``(28, 28, 1)``、输出 ``Dense(10, softmax)``，
  由 ``train.py`` 统一编译（同一套优化器、损失与指标）；
- 模型结构写在各自的模型文件里，本模块只负责注册与元信息；
- 构建函数采用延迟导入（调用时才导入 TensorFlow 与对应模型文件），
  只查询 ``MODEL_INFO`` 时无需加载 TensorFlow。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:  # 仅用于类型标注，运行时不导入 TensorFlow / keras
    from tensorflow import keras

# 模型元信息：display_name 中文名、description 一句话结构特点、role 模型定位
MODEL_INFO: dict[str, dict[str, str]] = {
    "mlp": {
        "display_name": "多层感知机（MLP）",
        "description": "展平 784 维后接两层全连接（512→256）+ Dropout 的基线模型，不含卷积，用于对照说明空间先验的价值。",
        "role": "baseline",
    },
    "lenet5": {
        "display_name": "改进版 LeNet-5",
        "description": "经典 LeNet-5 的小尺寸改进：5×5 / 3×3 卷积 + tanh + 平均池化 + 84 维全连接，参数量最小。",
        "role": "classic",
    },
    "cnn": {
        "display_name": "改进卷积神经网络（CNN）",
        "description": "三组 Conv-BN-ReLU 堆叠（32/64/128 通道）+ MaxPool + Dropout，Flatten 后接 128 维全连接，精度优先的主力模型。",
        "role": "flagship",
    },
    "minivgg": {
        "display_name": "小型 VGG 网络（MiniVGG）",
        "description": "VGG 风格的小卷积堆叠（32/64/128 通道各两层 3×3 卷积 + BN），以全局平均池化替代大分类头，参数量约 0.31M。",
        "role": "advanced",
    },
    "miniresnet": {
        "display_name": "小型残差网络（MiniResNet）",
        "description": "带残差连接的 MiniResNet：32→64→128 通道三个 stage、每 stage 两个 BasicBlock，stride=2 下采样 + 1×1 投影捷径，GAP 后分类。",
        "role": "advanced",
    },
}


# ---------------------------------------------------------------- 延迟构建函数
def _build_mlp() -> "keras.Model":
    from .mlp import build_mlp

    return build_mlp()


def _build_lenet5() -> "keras.Model":
    from .lenet5 import build_lenet5

    return build_lenet5()


def _build_cnn() -> "keras.Model":
    from .cnn import build_cnn

    return build_cnn()


def _build_minivgg() -> "keras.Model":
    from .minivgg import build_minivgg

    return build_minivgg()


def _build_miniresnet() -> "keras.Model":
    from .miniresnet import build_miniresnet

    return build_miniresnet()


# 模型名 → 无参构建函数（键顺序与 config.MODEL_NAMES 一致）
MODEL_BUILDERS: dict[str, Callable[[], "keras.Model"]] = {
    "mlp": _build_mlp,
    "lenet5": _build_lenet5,
    "cnn": _build_cnn,
    "minivgg": _build_minivgg,
    "miniresnet": _build_miniresnet,
}


def _check_name(name: str) -> None:
    """校验模型名；未知名字抛出 ValueError 并列出可选值。"""
    if not isinstance(name, str) or name not in MODEL_BUILDERS:
        choices = "、".join(MODEL_BUILDERS)
        raise ValueError(f"未知模型名 {name!r}，可选值：{choices}")


def build_model(name: str) -> "keras.Model":
    """按名称构建未编译的 Keras 模型；未知名称抛 ValueError（列出可选值）。"""
    _check_name(name)
    return MODEL_BUILDERS[name]()


def get_model_info(name: str) -> dict[str, str]:
    """返回模型元信息（display_name / description / role）的副本；未知名称抛 ValueError。"""
    _check_name(name)
    return dict(MODEL_INFO[name])
