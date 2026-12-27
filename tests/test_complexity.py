"""复杂度模块单元测试：参数量、精确 MACs、FLOPs 换算、权重体积、模型画像与推理计时。"""
from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from digitrec import complexity
from digitrec.models import build_model


def _conv_model_8x8() -> keras.Model:
    """8×8×1 输入 → Conv2D(8, 3×3, valid) → Flatten(288) → Dense(10) 的极小模型。"""
    inputs = keras.Input(shape=(8, 8, 1))
    x = keras.layers.Conv2D(8, kernel_size=3, padding="valid", name="conv")(inputs)
    x = keras.layers.Flatten(name="flatten")(x)
    outputs = keras.layers.Dense(10, name="logits")(x)
    return keras.Model(inputs, outputs, name="tiny_conv")


def _dense_model() -> keras.Model:
    """16 维输入 → Dense(10) 的极小模型。"""
    inputs = keras.Input(shape=(16,))
    outputs = keras.layers.Dense(10, name="dense")(inputs)
    return keras.Model(inputs, outputs, name="tiny_dense")


# ============================================================ 精确 MACs
def test_conv2d_macs_精确值():
    model = _conv_model_8x8()
    rows = complexity.layer_macs(model)
    assert [row["type"] for row in rows] == ["InputLayer", "Conv2D", "Flatten", "Dense"]

    conv = rows[1]
    assert conv["layer"] == "conv"
    # 8×8 valid 3×3 → 6×6×8
    assert conv["output_shape"] == [None, 6, 6, 8]
    # out_h × out_w × out_c × in_c × kh × kw = 6×6×8×1×3×3 = 2592
    assert conv["macs"] == 2592
    # InputLayer / Flatten 不计 MACs
    assert rows[0]["macs"] == 0 and rows[2]["macs"] == 0
    # Dense：in × out = (6×6×8) × 10 = 2880
    assert rows[3]["output_shape"] == [None, 10]
    assert rows[3]["macs"] == 2880
    assert complexity.total_macs(model) == 2592 + 2880


def test_dense_macs_精确值():
    model = _dense_model()
    rows = complexity.layer_macs(model)
    assert len(rows) == 2
    assert rows[0]["type"] == "InputLayer" and rows[0]["macs"] == 0
    dense = rows[1]
    assert dense["layer"] == "dense" and dense["type"] == "Dense"
    assert dense["output_shape"] == [None, 10]
    # in × out = 16 × 10 = 160
    assert dense["macs"] == 160
    assert complexity.total_macs(model) == 160
    # 1 MAC = 2 FLOPs
    assert complexity.macs_to_flops(160) == 320
    assert complexity.macs_to_flops(0) == 0


def test_same_padding与分组卷积的_macs():
    inputs = keras.Input(shape=(5, 5, 4))
    outputs = keras.layers.Conv2D(4, kernel_size=3, padding="same", groups=2, name="gconv")(inputs)
    model = keras.Model(inputs, outputs)
    row = complexity.layer_macs(model)[-1]
    assert row["output_shape"] == [None, 5, 5, 4]
    # out 5×5×4，每组输入通道 4/2 = 2，核 3×3 → 5×5×4×2×9 = 1800
    assert row["macs"] == 1800


def test_形状未知时安全跳过不报错():
    inputs = keras.Input(shape=(None, None, 1))
    outputs = keras.layers.Conv2D(8, kernel_size=3, padding="same", name="dyn_conv")(inputs)
    model = keras.Model(inputs, outputs)
    rows = complexity.layer_macs(model)
    assert len(rows) == 2
    assert rows[-1]["layer"] == "dyn_conv"
    assert rows[-1]["output_shape"] == [None, None, None, 8]
    assert rows[-1]["macs"] == 0  # 含 None 的 shape 不猜测，记 0
    assert complexity.total_macs(model) == 0


def test_逐层字段完整且_macs_为非负整数():
    model = _conv_model_8x8()
    rows = complexity.layer_macs(model)
    assert len(rows) == len(model.layers)
    for row in rows:
        assert set(row) == {"layer", "type", "output_shape", "macs"}
        assert isinstance(row["layer"], str) and row["layer"]
        assert isinstance(row["type"], str) and row["type"]
        assert isinstance(row["output_shape"], list)
        assert all(d is None or isinstance(d, int) for d in row["output_shape"])
        assert isinstance(row["macs"], int) and row["macs"] >= 0


def test_mlp_全连接层_macs_口径():
    model = build_model("mlp")
    rows = {row["layer"]: row for row in complexity.layer_macs(model)}
    assert rows["fc1"]["macs"] == 784 * 512 == 401_408
    assert rows["fc2"]["macs"] == 512 * 256 == 131_072
    assert rows["probs"]["macs"] == 256 * 10 == 2_560
    # 输入 / 展平 / Dropout 不计 MACs
    assert rows["image"]["macs"] == rows["flatten"]["macs"] == 0
    assert rows["drop1"]["macs"] == rows["drop2"]["macs"] == 0
    assert complexity.total_macs(model) == 784 * 512 + 512 * 256 + 256 * 10 == 535_040


# ============================================================ 参数量与体积
def test_count_parameters_包含_BN_不可训练权重():
    inputs = keras.Input(shape=(8, 8, 1))
    x = keras.layers.Conv2D(4, 3, use_bias=False, name="conv")(inputs)
    x = keras.layers.BatchNormalization(name="bn")(x)
    x = keras.layers.Flatten(name="flatten")(x)
    outputs = keras.layers.Dense(10, name="out")(x)
    model = keras.Model(inputs, outputs)

    params = complexity.count_parameters(model)
    # Conv 4×3×3×1 = 36；BN gamma/beta 共 8 可训练 + moving_mean/var 共 8 不可训练；
    # Dense 144×10 + 10 = 1450
    assert params == {"total": 1502, "trainable": 1494, "non_trainable": 8}
    assert params["total"] == params["trainable"] + params["non_trainable"] == model.count_params()
    assert all(isinstance(v, int) for v in params.values())


def test_model_size_bytes_按权重元素与_dtype_计算():
    model = _conv_model_8x8()
    # Conv 8×3×3×1 + 8 = 80；Dense 288×10 + 10 = 2890 → 共 2970 个 float32 权重
    assert model.count_params() == 2970
    assert complexity.model_size_bytes(model) == 2970 * 4 == 11_880
    assert complexity.model_size_bytes(model) == sum(int(np.prod(w.shape)) * 4 for w in model.weights)


def test_file_size_bytes_读取文件体积并校验缺失(tmp_path):
    target = tmp_path / "model.keras"
    target.write_bytes(b"x" * 123)
    assert complexity.file_size_bytes(target) == 123
    assert complexity.file_size_bytes(str(target)) == 123
    with pytest.raises(FileNotFoundError, match="文件不存在"):
        complexity.file_size_bytes(tmp_path / "missing.keras")


# ============================================================ 三个代表模型的整体画像与推理耗时
@pytest.mark.parametrize("name", ["mlp", "lenet5", "cnn"])
def test_代表模型复杂度指标为正且推理耗时合理(name):
    model = build_model(name)
    profile = complexity.model_profile(model)

    assert profile["params_total"] > 0
    assert profile["params"]["total"] == profile["params_total"] == model.count_params()
    assert profile["params_trainable"] + profile["params_non_trainable"] == profile["params_total"]
    assert profile["total_macs"] > 0
    assert profile["flops"] == 2 * profile["total_macs"] == 2 * complexity.total_macs(model)
    # 五个模型的权重均为 float32，体积 = 参数量 × 4 字节
    assert profile["size_bytes"] == profile["params_total"] * 4 > 0
    assert profile["input_shape"] == [None, 28, 28, 1]
    assert profile["output_shape"] == [None, 10]

    # 默认口径：预热 10 次 + 计时 100 次取中位数，应为正数且 ≤ 1000ms（CPU 上远小于此）
    ms = complexity.measure_inference_ms(model)
    assert isinstance(ms, float)
    assert 0.0 < ms <= 1000.0
    assert ms == round(ms, 3)


def test_measure_inference_ms_支持自定义输入并校验非法参数():
    model = build_model("mlp")
    x_batch = np.zeros((1, 28, 28, 1), dtype=np.float32)
    x_no_batch = np.zeros((28, 28, 1), dtype=np.float32)
    ms_batch = complexity.measure_inference_ms(model, x_batch, warmup=2, runs=10)
    ms_no_batch = complexity.measure_inference_ms(model, x_no_batch, warmup=2, runs=10)
    assert 0.0 < ms_batch <= 1000.0
    assert 0.0 < ms_no_batch <= 1000.0

    with pytest.raises(ValueError, match="不匹配"):
        complexity.measure_inference_ms(model, np.zeros((1, 10, 10, 1), dtype=np.float32), warmup=1, runs=2)
    with pytest.raises(ValueError, match="runs"):
        complexity.measure_inference_ms(model, warmup=1, runs=0)
    with pytest.raises(ValueError, match="warmup"):
        complexity.measure_inference_ms(model, warmup=-1, runs=2)
