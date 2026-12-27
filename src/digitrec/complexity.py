"""模型复杂度统计：参数量、逐层 MACs/FLOPs、权重体积与 CPU 推理耗时。

口径（对应 docs/02-architecture.md 第 5 节）：
- 参数量：Keras 模型全部权重（含 BatchNorm 的滑动均值/方差等不可训练权重），即 ``model.count_params()``；
- 计算量：**单样本前向**的乘加次数（MACs），逐层解析计算：
    * Conv2D：``out_h × out_w × out_c × (in_c / groups) × kh × kw``；
    * Dense ：``in_features × out_features``；
    * BatchNorm / 激活 / 池化 / Dropout / Flatten 等不计 MACs（记 0）；
  ``1 MAC = 2 FLOPs``（乘法 + 加法）；输出形状含 ``None`` 或未知时该层 MACs 记 0，安全跳过不报错；
- 模型体积：全部权重元素个数 × dtype 字节数（float32 下等于 参数量 × 4），不含优化器状态与文件头；
- 推理耗时：batch=1 单样本，先预热 ``warmup`` 次，再用 ``time.perf_counter()`` 计时 ``runs`` 次，
  取中位数（毫秒，保留 3 位小数），不依赖 TensorFlow Profiler。

本模块只做只读统计，不修改模型；带 ``time`` 计时的函数在 CPU 上同样适用。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow import keras

# 默认推理计时参数（与架构文档一致：预热 10 次，计时 100 次取中位数）
DEFAULT_WARMUP = 10
DEFAULT_RUNS = 100


# ============================================================ 参数量
def count_parameters(model: keras.Model) -> dict[str, int]:
    """统计模型参数量：``total`` / ``trainable`` / ``non_trainable``（均为 int）。

    ``total`` 取 ``model.count_params()``；可训练/不可训练分别按 ``trainable_weights`` 与
    ``non_trainable_weights`` 的形状乘积求和（BatchNorm 的 moving_mean / moving_var 属于不可训练）。
    """
    total = int(model.count_params())
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))
    return {"total": total, "trainable": trainable, "non_trainable": non_trainable}


# ============================================================ 逐层 MACs
def _shape_to_list(shape: Any) -> list[int | None]:
    """把 Keras 形状（tuple / TensorShape / None）转成仅含 int 或 None 的列表。"""
    if shape is None:
        return []
    return [None if d is None else int(d) for d in shape]


def _layer_output_shape(layer: Any) -> list[int | None]:
    """安全获取层的输出形状；取不到时返回空列表（该层 MACs 按 0 处理）。"""
    try:
        return _shape_to_list(layer.output.shape)
    except (AttributeError, ValueError, RuntimeError):
        return []


def _layer_input_shape(layer: Any) -> list[int | None]:
    """安全获取层的输入形状；取不到时返回空列表。"""
    try:
        return _shape_to_list(layer.input.shape)
    except (AttributeError, ValueError, RuntimeError):
        return []


def _conv2d_macs(layer: Any, out_shape: list[int | None], in_shape: list[int | None]) -> int:
    """Conv2D 单样本 MACs = out_h × out_w × out_c × (in_c / groups) × kh × kw。"""
    if len(out_shape) != 4 or len(in_shape) != 4:
        return 0
    out_h, out_w, out_c, in_c = out_shape[1], out_shape[2], out_shape[3], in_shape[3]
    if None in (out_h, out_w, out_c, in_c):
        return 0  # 动态/未知空间或通道尺寸：安全跳过
    kh, kw = (int(v) for v in layer.kernel_size)
    groups = int(getattr(layer, "groups", 1) or 1)
    in_per_group = int(in_c) // groups
    return int(out_h) * int(out_w) * int(out_c) * in_per_group * kh * kw


def _dense_macs(layer: Any, out_shape: list[int | None], in_shape: list[int | None]) -> int:
    """Dense 单样本 MACs = in_features × out_features。"""
    if not out_shape or not in_shape:
        return 0
    in_features, out_features = in_shape[-1], out_shape[-1]
    if in_features is None or out_features is None:
        return 0
    return int(in_features) * int(out_features)


def layer_macs(model: keras.Model) -> list[dict[str, Any]]:
    """逐层统计单样本前向 MACs。

    返回列表，元素按 ``model.layers`` 顺序排列，每项包含：
    ``layer``（层名）、``type``（层类名）、``output_shape``（list，可能含 None）、``macs``（int）。
    仅 Conv2D 与 Dense 产生非零 MACs，其余层（InputLayer / BatchNormalization / ReLU / 池化 /
    Dropout / Flatten 等）记 0；形状未知或含 None 时该层记 0，不抛异常。
    """
    rows: list[dict[str, Any]] = []
    for layer in model.layers:
        out_shape = _layer_output_shape(layer)
        in_shape = _layer_input_shape(layer)
        macs = 0
        if isinstance(layer, keras.layers.Conv2D):
            macs = _conv2d_macs(layer, out_shape, in_shape)
        elif isinstance(layer, keras.layers.Dense):
            macs = _dense_macs(layer, out_shape, in_shape)
        rows.append(
            {
                "layer": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": out_shape,
                "macs": int(macs),
            }
        )
    return rows


def total_macs(model: keras.Model) -> int:
    """模型单样本前向总 MACs（逐层 MACs 之和）。"""
    return int(sum(row["macs"] for row in layer_macs(model)))


def macs_to_flops(macs: int) -> int:
    """MACs → FLOPs：1 次乘加（MAC）= 1 次乘法 + 1 次加法 = 2 FLOPs。"""
    return int(macs) * 2


# ============================================================ 权重体积
def _dtype_itemsize(dtype: Any) -> int:
    """把权重 dtype（Keras 中通常是字符串如 ``"float32"``）转成字节数。"""
    name = getattr(dtype, "name", dtype)  # 兼容 tf.DType：tf.float32.name == "float32"
    try:
        return int(np.dtype(str(name)).itemsize)
    except TypeError:
        return 4  # 极端情况下退回 float32 的字节数


def model_size_bytes(model: keras.Model) -> int:
    """权重理论体积（字节）：sum(元素个数 × dtype 字节数)，即 float32 下的 ``参数量 × 4``。"""
    total = 0
    for weight in model.weights:
        n_elements = int(np.prod(weight.shape)) if len(weight.shape) > 0 else 1
        total += n_elements * _dtype_itemsize(weight.dtype)
    return int(total)


def file_size_bytes(path: str | Path) -> int:
    """已保存文件（如 ``.keras`` 权重文件）的字节数；文件不存在时抛 FileNotFoundError。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"文件不存在：{p}")
    return int(p.stat().st_size)


# ============================================================ 推理计时
def _default_sample(model: keras.Model) -> np.ndarray:
    """按模型输入形状构造一个随机 float32 单样本（默认 (1, 28, 28, 1)，值域 [0, 1]）。"""
    in_shape = _shape_to_list(model.input_shape)
    spatial = tuple(d if d is not None else 1 for d in in_shape[1:])
    if not spatial:
        raise ValueError(f"无法从模型输入形状 {in_shape} 推导样本形状")
    rng = np.random.default_rng(0)
    return rng.random((1, *spatial), dtype=np.float32)


def measure_inference_ms(
    model: keras.Model,
    x: np.ndarray | None = None,
    warmup: int = DEFAULT_WARMUP,
    runs: int = DEFAULT_RUNS,
) -> float:
    """测量单样本推理耗时（毫秒，中位数，保留 3 位小数）。

    参数
    ----
    model : keras.Model，已构建（建议用 inference 模式：``model(x, training=False)``）
    x : 可选，样本数组；为空时用随机 ``(1, 28, 28, 1)`` float32；也接受不带 batch 维的 ``(28, 28, 1)``
    warmup : 预热次数（默认 10，不计时，排除首次调用的图追踪 / 缓存开销）
    runs : 计时次数（默认 100，取中位数抵抗系统抖动）

    实现：每次直接调用 ``model(x, training=False)`` 做 eager 前向，用 ``time.perf_counter()`` 计时。
    """
    warmup = int(warmup)
    runs = int(runs)
    if warmup < 0:
        raise ValueError(f"warmup 不能为负数，实际为 {warmup}")
    if runs <= 0:
        raise ValueError(f"runs 应为正整数，实际为 {runs}")

    in_shape = _shape_to_list(model.input_shape)
    if x is None:
        sample = _default_sample(model)
    else:
        sample = np.asarray(x, dtype=np.float32)
        if sample.ndim == len(in_shape) - 1:  # 不带 batch 维 → 补成 (1, ...)
            sample = sample[np.newaxis, ...]
        expected = tuple(in_shape[1:])
        if sample.shape[1:] != expected:
            raise ValueError(f"输入样本形状 {sample.shape} 与模型输入 {tuple(in_shape)} 不匹配")

    # 预热：让底层算子选择 / 内存分配稳定下来
    for _ in range(warmup):
        model(sample, training=False)

    # 正式计时：逐次调用取中位数
    times_ms: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        model(sample, training=False)
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return round(float(np.median(times_ms)), 3)


# ============================================================ 汇总
def model_profile(model: keras.Model) -> dict[str, Any]:
    """汇总单个模型的复杂度画像（可直接 JSON 序列化）。

    返回字段：``params``（count_parameters 的 dict）、``params_total``、``params_trainable``、
    ``params_non_trainable``、``total_macs``、``flops``、``size_bytes``、
    ``input_shape``、``output_shape``。
    """
    params = count_parameters(model)
    macs = total_macs(model)
    return {
        "input_shape": _shape_to_list(model.input_shape),
        "output_shape": _shape_to_list(model.output_shape),
        "params": params,
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "params_non_trainable": params["non_trainable"],
        "total_macs": macs,
        "flops": macs_to_flops(macs),
        "size_bytes": model_size_bytes(model),
    }
