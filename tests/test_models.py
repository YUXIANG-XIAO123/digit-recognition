"""模型工厂单元测试：五模型可构建、输入输出形状、参数量、权重有限性与注册表一致性。"""
from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from digitrec import config
from digitrec.models import MODEL_BUILDERS, MODEL_INFO, build_model, get_model_info

# 参数量合理范围（下限, 上限），按模型结构设计值留出余量
PARAM_RANGES = {
    "mlp": (500_000, 600_000),  # 设计值 535,818（约 53.6 万）
    "lenet5": (250_000, 300_000),  # 设计值 272,906（约 27.3 万）
    "cnn": (200_000, 3_500_000),  # 设计值 437,034（约 43.7 万）
    "minivgg": (100_000, 3_500_000),  # 设计值 305,578（约 0.31M）
    "miniresnet": (300_000, 3_500_000),  # 设计值 698,282（约 0.70M）
}
# 与结构说明一致的参数量精确值（模型结构被有意修改时需同步更新文档与本表）
EXPECTED_PARAMS = {
    "mlp": 535_818,
    "lenet5": 272_906,
    "cnn": 437_034,
    "minivgg": 305_578,
    "miniresnet": 698_282,
}
VALID_ROLES = {"baseline", "classic", "flagship", "advanced"}


@pytest.fixture(scope="module")
def built_models():
    """五个模型各构建一次（模块级缓存，避免重复构建）。"""
    return {name: build_model(name) for name in config.MODEL_NAMES}


def _activation_name(layer) -> str | None:
    """取层激活函数的名字（如 'relu' / 'tanh' / 'softmax'），没有激活函数返回 None。"""
    fn = getattr(layer, "activation", None)
    return getattr(fn, "__name__", None)


def _count(model, layer_cls) -> int:
    return sum(1 for layer in model.layers if isinstance(layer, layer_cls))


# ============================================================ 注册表
def test_注册表键与配置一致():
    assert config.MODEL_NAMES == ("mlp", "lenet5", "cnn", "minivgg", "miniresnet")
    assert tuple(MODEL_BUILDERS.keys()) == config.MODEL_NAMES
    assert tuple(MODEL_INFO.keys()) == config.MODEL_NAMES
    assert all(callable(builder) for builder in MODEL_BUILDERS.values())
    for name in config.MODEL_NAMES:
        info = MODEL_INFO[name]
        assert {"display_name", "description", "role"} <= set(info), name
        for key in ("display_name", "description", "role"):
            assert isinstance(info[key], str) and info[key].strip(), f"{name}.{key} 不能为空"
        assert info["role"] in VALID_ROLES, f"{name} 的 role 非法：{info['role']}"
        # 显示名应为中文（至少含一个中文字符），便于报告与 GUI 展示
        assert any("\u4e00" <= ch <= "\u9fff" for ch in info["display_name"]), name


def test_get_model_info_返回副本且内容一致():
    for name in config.MODEL_NAMES:
        info = get_model_info(name)
        assert info == MODEL_INFO[name]
        info["display_name"] = "被外部修改"
        info["extra"] = "x"
        assert MODEL_INFO[name]["display_name"] != "被外部修改"
        assert "extra" not in MODEL_INFO[name]


def test_未知模型名抛出_ValueError_并列出可选值():
    for bad in ("resnet", "MLP", "", None):
        with pytest.raises(ValueError) as excinfo:
            build_model(bad)  # type: ignore[arg-type]
        message = str(excinfo.value)
        assert "未知模型名" in message
        for name in config.MODEL_NAMES:
            assert name in message, f"错误信息应列出可选值 {name}：{message}"
        with pytest.raises(ValueError, match="未知模型名"):
            get_model_info(bad)  # type: ignore[arg-type]


# ============================================================ 五模型构建与形状
def test_五个模型均可构建且返回未编译模型(built_models):
    assert set(built_models) == set(config.MODEL_NAMES)
    for name, model in built_models.items():
        assert isinstance(model, keras.Model), name
        assert model.name == name
        assert model.compiled is False, f"{name} 应返回未编译模型（由 train.py 统一编译）"
        assert getattr(model, "optimizer", None) is None


def test_输入输出形状与_softmax_输出(built_models):
    rng = np.random.default_rng(0)
    x = rng.random((4, 28, 28, 1), dtype=np.float32)
    for name, model in built_models.items():
        assert tuple(model.input_shape) == (None, 28, 28, 1), name
        assert tuple(model.output_shape) == (None, 10), name
        # 最后一层是 Dense(10, softmax)
        last = model.layers[-1]
        assert isinstance(last, keras.layers.Dense), name
        assert last.units == 10 and _activation_name(last) == "softmax", name
        # 前向一批随机样本：输出 (B, 10)，取值 [0, 1]、有限、每行概率和为 1
        y = np.asarray(model(x, training=False))
        assert y.shape == (4, 10), name
        assert np.isfinite(y).all(), name
        assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0 + 1e-6, name
        assert np.allclose(y.sum(axis=1), 1.0, atol=1e-5), name
    # 首层不写死 batch：单样本同样可以前向
    for name, model in built_models.items():
        y1 = np.asarray(model(x[:1], training=False))
        assert y1.shape == (1, 10), name


def test_参数量在合理范围且符合设计值(built_models):
    for name, model in built_models.items():
        n_params = int(model.count_params())
        lo, hi = PARAM_RANGES[name]
        assert lo <= n_params <= hi, f"{name} 参数量 {n_params} 不在 [{lo}, {hi}] 内"
        assert n_params == EXPECTED_PARAMS[name], f"{name} 参数量 {n_params} 与设计值 {EXPECTED_PARAMS[name]} 不一致"


def test_不同模型权重全部为有限值(built_models):
    for name, model in built_models.items():
        assert len(model.weights) > 0, name
        for weight in model.weights:
            values = np.asarray(weight.numpy())
            assert np.isfinite(values).all(), f"{name} 的权重 {weight.path} 含 NaN/Inf"


# ============================================================ 结构特征
def test_各模型结构符合设计(built_models):
    mlp = built_models["mlp"]
    assert _count(mlp, keras.layers.Conv2D) == 0, "MLP 不应含卷积层"
    assert _count(mlp, keras.layers.Dense) == 3
    assert _count(mlp, keras.layers.Dropout) == 2

    lenet5 = built_models["lenet5"]
    assert _count(lenet5, keras.layers.Conv2D) == 3
    assert _count(lenet5, keras.layers.AveragePooling2D) == 2
    assert _count(lenet5, keras.layers.BatchNormalization) == 0
    conv_and_dense = [
        layer for layer in lenet5.layers if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense))
    ]
    for layer in conv_and_dense[:-1]:  # 除输出层外全部 tanh
        assert _activation_name(layer) == "tanh", layer.name

    cnn = built_models["cnn"]
    assert _count(cnn, keras.layers.Conv2D) == 6
    assert _count(cnn, keras.layers.BatchNormalization) == 7  # 6 个卷积后 + 1 个全连接后
    assert _count(cnn, keras.layers.MaxPooling2D) == 3
    assert _count(cnn, keras.layers.Dropout) == 4
    assert _count(cnn, keras.layers.Flatten) == 1

    minivgg = built_models["minivgg"]
    assert _count(minivgg, keras.layers.Conv2D) == 6
    assert _count(minivgg, keras.layers.BatchNormalization) == 6
    assert _count(minivgg, keras.layers.MaxPooling2D) == 2
    assert _count(minivgg, keras.layers.GlobalAveragePooling2D) == 1
    assert _count(minivgg, keras.layers.Flatten) == 0, "MiniVGG 用 GAP 替代 Flatten"

    miniresnet = built_models["miniresnet"]
    assert _count(miniresnet, keras.layers.Add) == 6, "3 个 stage × 2 个残差块 = 6 次残差相加"
    assert _count(miniresnet, keras.layers.Conv2D) == 15  # stem 1 + 主分支 12 + 1×1 投影 2
    assert _count(miniresnet, keras.layers.BatchNormalization) == 15  # stem 1 + 6 个 block×2 + 投影 2
    assert _count(miniresnet, keras.layers.GlobalAveragePooling2D) == 1
    assert _count(miniresnet, keras.layers.Flatten) == 0, "MiniResNet 用 GAP 替代 Flatten"
