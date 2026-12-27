"""评估与报告：压力测试、TTA / 集成增益、复杂度对比与图表报告。

模块职责（对应 docs/01-requirements.md 2.3 / 6 节、docs/02-architecture.md 第 5、8 节）：
- 压力变换 ``stress_transforms``：对测试集批量生成 9 种确定性变体
  （旋转 ±15°、平移 4px、缩放 0.8/1.2、笔画加粗/变细、高斯噪声 σ=0.2），
  输出 float32 ``(N, 28, 28, 1)``、值域 [0, 1]；纯 NumPy 向量化实现，无需 TensorFlow 图。
- 准确率评估 ``predict_accuracy``：分批前向取 argmax；``tta=True`` 时在每个 batch 内生成
  7 个视图（原图 + 上下左右各平移 1px + ±8° 旋转）逐视图求概率再平均（黑底填充）。
- 集成 ``ensemble_probs`` / ``ensemble_accuracy``：多模型概率平均（软投票）。
- 总流程 ``evaluate_all``：加载已有模型 → 干净测试集准确率 / TTA / 压力矩阵 / Top-3 集成 /
  复杂度画像与推理耗时 → 写出 ``stress_metrics.json`` 并调用 ``write_reports`` 生成
  ``reports/comparison.json``、``comparison.md`` 与 4 张 200 dpi PNG 图表。
- 报告 ``write_reports``：中文字体自动选择（Microsoft YaHei / SimHei / Noto Sans SC 等），
  找不到中文字体时图上改用英文标题避免乱码；文本报告中不写本机绝对路径。

命令行（在仓库根目录，需 ``PYTHONPATH=src`` 或安装包）::

    PYTHONPATH=src python -m digitrec.evaluate --models cnn,minivgg --samples 200
    PYTHONPATH=src python -m digitrec.evaluate                 # 全部可用模型、10000 张全量

坐标约定：图像坐标 x 向右、y 向下（与 NumPy 数组 ``[row, col]`` 一致）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from tensorflow import keras

from . import complexity, config, data, paths, preprocess
from .infer import ENSEMBLE_TOP_K, METRICS_FILENAME, MODEL_FILENAME, available_models
from .models import get_model_info
from .paths import PROJECT_ROOT

# ---------------------------------------------------------------- 评估常量
EVAL_BATCH_SIZE = 256  # 默认推理批大小
DEFAULT_SAMPLES = 10000  # 默认评估条数（MNIST 测试集全量）
INFERENCE_WARMUP = 10  # 推理计时预热次数
INFERENCE_RUNS = 50  # 推理计时采样次数（取中位数）
NOISE_SIGMA = 0.2  # 高斯噪声标准差
TARGET_ACCURACY = 0.995  # 进阶目标：≥ 99.5%
BASELINE_ACCURACY = 0.99  # 课程底线：≥ 99.0%
REPORT_CHARTS = (
    "training_curves.png",
    "accuracy_comparison.png",
    "complexity_comparison.png",
    "stress_accuracy.png",
)

# 9 种压力变体的键名（顺序即报告中的展示顺序）与语义说明
STRESS_TRANSFORMS: tuple[str, ...] = (
    "rotate_p15",
    "rotate_m15",
    "shift_p4",
    "shift_m4",
    "scale_08",
    "scale_12",
    "thick",
    "thin",
    "noise",
)
STRESS_DESCRIPTIONS: dict[str, str] = {
    "rotate_p15": "逆时针旋转 +15°（双线性插值，黑底填充）",
    "rotate_m15": "顺时针旋转 -15°（双线性插值，黑底填充）",
    "shift_p4": "向右平移 4 像素（空出区域填 0）",
    "shift_m4": "向下平移 4 像素（空出区域填 0）",
    "scale_08": "居中缩小到 0.8 倍（双线性插值，空白填 0）",
    "scale_12": "居中放大到 1.2 倍（超出画布裁切）",
    "thick": "笔画加粗：3×3 邻域最大值（膨胀）",
    "thin": "笔画变细：3×3 邻域最小值（腐蚀）",
    "noise": "高斯噪声 σ=0.2（固定种子），结果裁剪到 [0, 1]",
}

_ZH_FONT_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans SC",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Heiti SC",
    "Arial Unicode MS",
)


# ============================================================ 通用小工具
def _resolve_dir(path_like: str | Path | None) -> Path:
    """目录参数：显式传入优先，否则实时读取 ``paths.ARTIFACTS_DIR``（便于测试替换）。"""
    return Path(path_like) if path_like is not None else paths.ARTIFACTS_DIR


def _display_path(path: str | Path) -> str:
    """报告的路径展示：优先相对仓库根的 POSIX 路径；不在仓库内时只返回末尾名称（绝不写本机绝对路径）。"""
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return p.name or "artifacts"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """以 UTF-8、保留中文、缩进 2 写出 JSON。"""
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: str | Path) -> dict | None:
    """安全读取 JSON 对象；文件缺失 / 损坏 / 非对象时返回 None（不抛异常）。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _is_number(value: Any) -> bool:
    """是否为有限实数（排除 bool 与 NaN / inf）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return bool(np.isfinite(float(value)))


def _num_or_none(value: Any) -> float | None:
    """有限实数 → float，其余 → None。"""
    return round(float(value), 6) if _is_number(value) else None


def _int_or_none(value: Any) -> int | None:
    """有限实数 → int，其余 → None。"""
    return int(value) if _is_number(value) else None


def _fmt_opt(value: Any, spec: str = ".4f") -> str:
    """格式化可空数值，None 显示为 ``-``。"""
    return "-" if value is None else format(value, spec)


# ============================================================ 批量几何变换（纯 NumPy 向量化）
def _validate_images(x: np.ndarray, name: str = "x") -> np.ndarray:
    """校验并整理图像批次为 ``(N, 28, 28, 1)`` 的连续 float32（也接受 ``(N, 28, 28)`` 自动补通道）。"""
    raw = np.asarray(x)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., np.newaxis]
    size = config.IMAGE_SIZE
    if arr.ndim != 4 or arr.shape[1:] != (size, size, 1):
        raise ValueError(f"{name} 形状应为 (N, {size}, {size}, 1)，实际为 {raw.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _translate_batch(x3: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """批量平移 ``(N, H, W)`` 图像 (dy, dx) 像素（正值向下 / 向右），空出区域填 0。"""
    n, h, w = x3.shape
    out = np.zeros_like(x3)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    if sy1 > sy0 and sx1 > sx0:
        out[:, sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = x3[:, sy0:sy1, sx0:sx1]
    return out


def _bilinear_sample(x3: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    """在 ``(N, H, W)`` 图像上按源坐标网格 ``(H, W)`` 做双线性采样；越界邻居按 0（黑底）计。

    采用“输出像素 → 源坐标”的逆映射：4 个邻居先 clip 后 gather，再用 valid 掩码把越界邻居置 0，
    最后按双线性权重加权；结果天然是 [0, 1] 内原像素的凸组合。
    """
    _, h, w = x3.shape
    x0 = np.floor(src_x)
    y0 = np.floor(src_y)
    wx = (src_x - x0).astype(np.float32)
    wy = (src_y - y0).astype(np.float32)
    x0i = x0.astype(np.int32)
    y0i = y0.astype(np.int32)

    def _gather(yi: np.ndarray, xi: np.ndarray) -> np.ndarray:
        valid = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
        vals = x3[:, np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
        return np.where(valid[np.newaxis, :, :], vals, np.float32(0.0))

    top = _gather(y0i, x0i) * (1.0 - wx) + _gather(y0i, x0i + 1) * wx
    bottom = _gather(y0i + 1, x0i) * (1.0 - wx) + _gather(y0i + 1, x0i + 1) * wx
    out = top * (1.0 - wy) + bottom * wy
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _center_grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """以画布中心 ``((w-1)/2, (h-1)/2)`` 为原点的输出像素偏移网格 ``(ox, oy)``。"""
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    return (xx - cx).astype(np.float32), (yy - cy).astype(np.float32)


def _rotation_sample(x3: np.ndarray, angle_deg: float) -> np.ndarray:
    """绕画布中心旋转 ``angle_deg`` 度：正值 = 视觉逆时针（与 Pillow 一致），双线性插值、黑底填充。

    屏幕坐标（x 右、y 下）下视觉逆时针的前向矩阵为 ``M = [[c, s], [-s, c]]``，
    逆映射取转置：``src = M^T · o``，即 ``src_x = c·ox - s·oy``、``src_y = s·ox + c·oy``。
    """
    _, h, w = x3.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ox, oy = _center_grid(h, w)
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    src_x = c * ox - s * oy + cx
    src_y = s * ox + c * oy + cy
    return _bilinear_sample(x3, src_x, src_y)


def _scale_sample(x3: np.ndarray, factor: float) -> np.ndarray:
    """以画布中心为锚点缩放 ``factor`` 倍（<1 缩小、>1 放大裁切），双线性插值、空白填 0。"""
    _, h, w = x3.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ox, oy = _center_grid(h, w)
    inv = 1.0 / float(factor)
    return _bilinear_sample(x3, ox * inv + cx, oy * inv + cy)


def _morph_batch(x3: np.ndarray, mode: str) -> np.ndarray:
    """3×3 形态学：``mode="max"`` 取邻域最大值（膨胀/加粗），``"min"`` 取最小值（腐蚀/变细），越界按 0。

    以原图自身作为初值（中心必在 3×3 邻域内），因此加粗结果逐像素 ≥ 原图、变细结果逐像素 ≤ 原图。
    """
    out = x3.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = _translate_batch(x3, dy, dx)
            if mode == "max":
                np.maximum(out, shifted, out=out)
            else:
                np.minimum(out, shifted, out=out)
    return out


# ============================================================ 压力变换（对外）
def iter_stress_transforms(x: np.ndarray, seed: int = config.SEED) -> Iterator[tuple[str, np.ndarray]]:
    """惰性逐个产出 9 种压力变体 ``(键名, (N, 28, 28, 1) float32)``；一次只保留一个变体，降低峰值内存。

    除 ``noise`` 外所有变换都与种子无关；``noise`` 用 ``np.random.default_rng(seed)`` 加 σ=0.2 高斯噪声。
    """
    arr = _validate_images(x)
    n, h, w = arr.shape[0], arr.shape[1], arr.shape[2]
    if n == 0:
        for name in STRESS_TRANSFORMS:
            yield name, np.zeros((0, h, w, 1), dtype=np.float32)
        return

    x3 = np.ascontiguousarray(arr[..., 0], dtype=np.float32)

    def _wrap(y3: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(y3, dtype=np.float32)[..., np.newaxis]

    yield "rotate_p15", _wrap(_rotation_sample(x3, 15.0))  # 逆时针 +15°
    yield "rotate_m15", _wrap(_rotation_sample(x3, -15.0))  # 顺时针 -15°
    yield "shift_p4", _wrap(_translate_batch(x3, 0, 4))  # 向右 4px
    yield "shift_m4", _wrap(_translate_batch(x3, 4, 0))  # 向下 4px
    yield "scale_08", _wrap(_scale_sample(x3, 0.8))
    yield "scale_12", _wrap(_scale_sample(x3, 1.2))
    yield "thick", _wrap(_morph_batch(x3, "max"))
    yield "thin", _wrap(_morph_batch(x3, "min"))
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, NOISE_SIGMA, size=x3.shape).astype(np.float32)
    yield "noise", _wrap(np.clip(x3 + noise, 0.0, 1.0))


def stress_transforms(x: np.ndarray, seed: int = config.SEED) -> dict[str, np.ndarray]:
    """对测试集批量生成 9 种确定性压力变体。

    参数
    ----
    x : np.ndarray，形状 ``(N, 28, 28, 1)``（也接受 ``(N, 28, 28)``），float32、值域 [0, 1]
    seed : 仅用于 ``noise`` 变体的高斯噪声采样；相同输入 + 相同 seed 结果逐位一致

    返回
    ----
    dict[str, np.ndarray]：键为 :data:`STRESS_TRANSFORMS`（9 个），值为 float32 ``(N, 28, 28, 1)``、
    值域 [0, 1]、连续内存；形状与输入一致。
    """
    return dict(iter_stress_transforms(x, seed=seed))


# ============================================================ 模型加载与概率前向
def _normalize_model_names(models: Sequence[str] | str | None) -> list[str] | None:
    """整理模型名列表：支持逗号分隔字符串、去空白去重，校验合法后按 ``config.MODEL_NAMES`` 顺序返回。"""
    if models is None:
        return None
    raw = models.split(",") if isinstance(models, str) else list(models)
    names: list[str] = []
    for item in raw:
        name = str(item).strip()
        if not name:
            continue
        if name not in config.MODEL_NAMES:
            raise ValueError(f"未知模型名 {name!r}，可选值：{'、'.join(config.MODEL_NAMES)}")
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError("models 不能为空")
    return [name for name in config.MODEL_NAMES if name in names]


def load_models(
    models: Sequence[str] | None = None, models_dir: Path | None = None
) -> dict[str, keras.Model]:
    """加载已保存的模型权重，返回 ``{模型名: keras.Model}``（按 ``MODEL_NAMES`` 顺序）。

    - ``models=None``：加载 ``models_dir`` 下所有存在 ``model.keras`` 的模型（``available_models``）；
    - 显式指定模型名：校验名字合法且权重存在（缺失抛 FileNotFoundError 并给出训练命令）；
    - 统一 ``keras.models.load_model(..., compile=False)``：推理不需要优化器 / 损失配置；
    - ``models_dir=None`` 时使用 ``paths.ARTIFACTS_DIR``。
    """
    root = _resolve_dir(models_dir)
    requested = _normalize_model_names(models)
    if requested is None:
        names = available_models(root)
    else:
        missing = [name for name in requested if not (root / name / MODEL_FILENAME).is_file()]
        if missing:
            raise FileNotFoundError(
                f"未找到模型权重：artifacts/{missing[0]}/{MODEL_FILENAME}；"
                f"请先运行 `python -m digitrec.train --model {missing[0]}` 训练生成"
            )
        names = requested

    loaded: dict[str, keras.Model] = {}
    for name in names:
        path = root / name / MODEL_FILENAME
        try:
            loaded[name] = keras.models.load_model(str(path), compile=False)
        except Exception as exc:  # 文件损坏 / 版本不兼容统一转中文 RuntimeError
            raise RuntimeError(
                f"加载模型失败：artifacts/{name}/{MODEL_FILENAME}（{type(exc).__name__}: {exc}）"
            ) from exc
    return loaded


def _check_batch_size(batch_size: Any) -> int:
    """校验批大小为正整数。"""
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
        raise ValueError(f"batch_size 应为正整数，实际为 {batch_size!r}")
    return int(batch_size)


def _labels_array(y: np.ndarray, n: int) -> np.ndarray:
    """校验标签为一维、长度与图像条数一致，并转成 int64。"""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] != n:
        raise ValueError(f"标签 y 形状应为 ({n},)，实际为 {y_arr.shape}")
    return y_arr.astype(np.int64, copy=False)


def _forward_probs(model: keras.Model, xb: np.ndarray) -> np.ndarray:
    """对一批输入做一次前向，返回 ``(B, 10)`` float32 概率；输出形状异常时抛 RuntimeError。"""
    output = model(xb, training=False)
    probs = np.asarray(output.numpy() if hasattr(output, "numpy") else output, dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] != config.NUM_CLASSES:
        raise RuntimeError(f"模型输出形状应为 (B, {config.NUM_CLASSES})，实际为 {probs.shape}")
    return probs


def _iter_tta_views(xb: np.ndarray) -> Iterator[np.ndarray]:
    """批量生成 7 个 TTA 视图（形状均 ``(B, 28, 28, 1)``、float32、黑底填充）。

    顺序与 ``preprocess.make_tta_views`` 一致：原图、上移 1px、下移 1px、左移 1px、右移 1px、
    逆时针 +8°、顺时针 -8°。同一 batch 内一次性做完平移 / 旋转，避免逐样本循环。
    """
    yield xb
    x3 = np.ascontiguousarray(xb[..., 0], dtype=np.float32)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yield np.ascontiguousarray(_translate_batch(x3, dy, dx))[..., np.newaxis]
    for angle in (preprocess.TTA_ROTATION_DEG, -preprocess.TTA_ROTATION_DEG):
        yield np.ascontiguousarray(_rotation_sample(x3, angle))[..., np.newaxis]


def predict_accuracy(
    model: keras.Model,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = EVAL_BATCH_SIZE,
    tta: bool = False,
) -> float:
    """计算单个模型在 ``(x, y)`` 上的准确率（0..1 的 float）。

    - 普通模式：分批 ``model(xb, training=False)`` 取 argmax 与标签比较；
    - ``tta=True``：每个 batch 内生成 7 个视图（原图 + 上下左右各 1px 平移 + ±8° 旋转），
      逐视图前向并累加概率，按平均概率 argmax 后再与标签比较（逐视图计算，峰值内存只多一个视图）；
    - x 形状 ``(N, 28, 28, 1)``（也接受 ``(N, 28, 28)``），y 形状 ``(N,)``，N 必须 ≥ 1。
    """
    batch_size = _check_batch_size(batch_size)
    x_arr = _validate_images(x)
    n = int(x_arr.shape[0])
    if n == 0:
        raise ValueError("评估样本不能为空（x 至少 1 条）")
    y_arr = _labels_array(y, n)

    correct = 0
    for start in range(0, n, batch_size):
        xb = x_arr[start : start + batch_size]
        yb = y_arr[start : start + batch_size]
        if not tta:
            pred = np.argmax(_forward_probs(model, xb), axis=1)
        else:
            total: np.ndarray | None = None
            views = 0
            for view in _iter_tta_views(xb):
                probs = _forward_probs(model, view)
                total = probs if total is None else total + probs
                views += 1
            pred = np.argmax(total / float(views), axis=1)
        correct += int(np.sum(pred == yb))
    return float(correct) / float(n)


def ensemble_probs(models: Sequence[keras.Model], x: np.ndarray, batch_size: int = EVAL_BATCH_SIZE) -> np.ndarray:
    """多模型软投票：对每个 batch 求各模型概率的算术平均，返回 ``(N, 10)`` float32 概率。"""
    model_list = list(models)
    if not model_list:
        raise ValueError("集成至少需要 1 个模型")
    batch_size = _check_batch_size(batch_size)
    x_arr = _validate_images(x)
    n = int(x_arr.shape[0])
    if n == 0:
        return np.zeros((0, config.NUM_CLASSES), dtype=np.float32)

    chunks: list[np.ndarray] = []
    for start in range(0, n, batch_size):
        xb = x_arr[start : start + batch_size]
        acc = np.zeros((xb.shape[0], config.NUM_CLASSES), dtype=np.float32)
        for model in model_list:
            acc += _forward_probs(model, xb)
        chunks.append(acc / float(len(model_list)))
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def ensemble_accuracy(
    models: Sequence[keras.Model],
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = EVAL_BATCH_SIZE,
) -> float:
    """集成准确率：对 :func:`ensemble_probs` 的平均概率取 argmax 与标签比较，返回 0..1 的 float。"""
    model_list = list(models)
    if not model_list:
        raise ValueError("集成至少需要 1 个模型")
    x_arr = _validate_images(x)
    n = int(x_arr.shape[0])
    if n == 0:
        raise ValueError("评估样本不能为空（x 至少 1 条）")
    y_arr = _labels_array(y, n)
    probs = ensemble_probs(model_list, x_arr, batch_size=batch_size)
    return float(np.sum(np.argmax(probs, axis=1) == y_arr)) / float(n)


# ============================================================ 对比行（纯函数）
def _safe_display_name(name: str) -> str:
    """模型中文展示名；未注册名字退回原名。"""
    try:
        return get_model_info(name)["display_name"]
    except (ValueError, KeyError):
        return str(name)


def _extract_stress(
    name: str, stress_result: dict[str, Any] | None
) -> tuple[dict[str, float], float | None, float | None]:
    """从 ``evaluate_all`` 结果（含 ``models`` 列表）或 ``{model: {transform: acc}}`` 提取压力数据。"""
    if not isinstance(stress_result, dict):
        return {}, None, None
    source: dict[str, Any] | None = None
    models_list = stress_result.get("models")
    if isinstance(models_list, list):
        for item in models_list:
            if isinstance(item, dict) and item.get("model") == name:
                source = item
                break
        if source is None:
            return {}, None, None
    elif isinstance(stress_result.get(name), dict):
        source = stress_result[name]
    else:
        return {}, None, None

    mean = _num_or_none(source.get("stress_mean"))
    minimum = _num_or_none(source.get("stress_min"))
    if isinstance(source.get("stress"), dict):
        stress = {k: float(v) for k, v in source["stress"].items() if _is_number(v)}
        return stress, mean, minimum
    # {transform: acc} 形式：优先取已知变换键，否则退回全部数值键
    stress = {k: float(v) for k, v in source.items() if k in STRESS_TRANSFORMS and _is_number(v)}
    if not stress:
        stress = {
            k: float(v)
            for k, v in source.items()
            if _is_number(v) and k not in ("stress_mean", "stress_min")
        }
    return stress, mean, minimum


def build_comparison_rows(
    metrics_by_model: dict[str, dict[str, Any]],
    stress_result: dict[str, Any] | None = None,
    profile_by_model: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """把训练 / 评估指标、复杂度画像与压力结果合并为对比行（纯函数，不读写文件）。

    参数
    ----
    metrics_by_model : ``{模型名: 指标 dict}``，至少含 ``test_accuracy``；可选 ``display_name``、
        ``test_accuracy_tta``、``params_total``、或直接给 ``evaluate_all`` 的模型条目（含 ``profile`` / ``stress``）
    stress_result : ``evaluate_all`` 结果 dict，或 ``{模型名: {变换名: 准确率}}``，或
        ``{模型名: {"stress": {...}, "stress_mean": ..., "stress_min": ...}}``；可为 None
    profile_by_model : ``{模型名: complexity.model_profile 风格 dict}``（可含 ``inference_ms``）

    返回
    ----
    list[dict]：按 ``test_accuracy`` 降序（缺失排最后，同分按 ``MODEL_NAMES`` 顺序）排列；
    每行字段：``model`` / ``display_name`` / ``test_accuracy`` / ``test_accuracy_tta`` /
    ``params_total`` / ``total_macs`` / ``flops`` / ``size_bytes`` / ``size_mb`` /
    ``inference_ms`` / ``stress_mean`` / ``stress_min`` / ``stress``（均无则为 None）。
    """
    rows: list[dict[str, Any]] = []
    profiles = profile_by_model if isinstance(profile_by_model, dict) else {}
    for name, metrics in (metrics_by_model or {}).items():
        metric = metrics if isinstance(metrics, dict) else {}
        profile: dict[str, Any] = {}
        if isinstance(metric.get("profile"), dict):
            profile.update(metric["profile"])
        if isinstance(profiles.get(name), dict):
            profile.update(profiles[name])

        stress, stress_mean, stress_min = _extract_stress(name, stress_result)
        if not stress and isinstance(metric.get("stress"), dict):
            stress = {k: float(v) for k, v in metric["stress"].items() if _is_number(v)}
        if stress_mean is None and _is_number(metric.get("stress_mean")):
            stress_mean = float(metric["stress_mean"])
        if stress_min is None and _is_number(metric.get("stress_min")):
            stress_min = float(metric["stress_min"])
        if stress and stress_mean is None:
            stress_mean = float(np.mean(list(stress.values())))
        if stress and stress_min is None:
            stress_min = float(np.min(list(stress.values())))

        size_bytes = _int_or_none(profile.get("size_bytes", metric.get("size_bytes")))
        rows.append(
            {
                "model": name,
                "display_name": metric.get("display_name") or _safe_display_name(name),
                "test_accuracy": _num_or_none(metric.get("test_accuracy")),
                "test_accuracy_tta": _num_or_none(metric.get("test_accuracy_tta")),
                "params_total": _int_or_none(profile.get("params_total", metric.get("params_total"))),
                "total_macs": _int_or_none(profile.get("total_macs")),
                "flops": _int_or_none(profile.get("flops")),
                "size_bytes": size_bytes,
                "size_mb": None if size_bytes is None else round(size_bytes / float(1024 * 1024), 6),
                "inference_ms": _num_or_none(profile.get("inference_ms", metric.get("inference_ms"))),
                "stress_mean": None if stress_mean is None else round(float(stress_mean), 6),
                "stress_min": None if stress_min is None else round(float(stress_min), 6),
                "stress": stress or None,
            }
        )

    order = {name: idx for idx, name in enumerate(config.MODEL_NAMES)}
    rows.sort(
        key=lambda r: (
            r["test_accuracy"] is None,
            -(r["test_accuracy"] or 0.0),
            order.get(r["model"], len(order)),
            str(r["model"]),
        )
    )
    return rows


# ============================================================ 总评估流程
def _display_name(name: str, recorded: dict | None) -> str:
    """优先取训练 metrics 中记录的 display_name，缺失时查注册表 / 退回原名。"""
    if isinstance(recorded, dict) and isinstance(recorded.get("display_name"), str) and recorded["display_name"]:
        return recorded["display_name"]
    return _safe_display_name(name)


def _training_summary(recorded: dict | None) -> dict[str, Any] | None:
    """从 artifacts/<model>/metrics.json 中提取可安全写入报告的字段子集（不含任何路径）。"""
    if not isinstance(recorded, dict):
        return None
    keys = (
        "seed",
        "epochs_requested",
        "epochs_run",
        "batch_size",
        "lr",
        "augment",
        "params_total",
        "test_accuracy",
        "test_loss",
        "best_val_accuracy",
        "train_time_s",
        "avg_epoch_time_s",
    )
    summary = {k: recorded[k] for k in keys if k in recorded}
    return summary or None


def evaluate_all(
    models: Sequence[str] | None = None,
    samples: int | None = None,
    batch_size: int = EVAL_BATCH_SIZE,
    do_stress: bool = True,
    do_tta: bool = True,
    do_ensemble: bool = True,
    models_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """端到端评估：干净准确率 + TTA + 压力矩阵 + Top-3 集成 + 复杂度 → JSON / Markdown / 图表。

    参数
    ----
    models : 模型名列表（默认全部已有权重的模型；按 ``MODEL_NAMES`` 顺序加载）
    samples : 非空时取测试集前 ``samples`` 条（默认 None = 全量 10000 条）；报告记录 ``test_count``
    batch_size : 推理批大小（默认 256）
    do_stress / do_tta / do_ensemble : 是否执行压力测试 / TTA / 集成（关闭时对应字段为 None 或 {}）
    models_dir : 模型与 history 所在根目录（默认 ``paths.ARTIFACTS_DIR`` 即 ``artifacts/``）
    output_dir : 评估产物输出根目录（默认 ``artifacts/``）；写出 ``stress_metrics.json``
        与 ``reports/{comparison.json,comparison.md,*.png}``

    返回
    ----
    dict：完整评估结果（同时落盘为 ``stress_metrics.json``），字段：
    ``generated_at``、``seed``、``samples``、``test_count``、``batch_size``、``output_dir``、
    ``models_dir``、``transforms``、``transform_descriptions``、``models``（每项含 model /
    display_name / test_accuracy / test_accuracy_tta / tta_gain / stress / stress_mean /
    stress_min / profile / training_metrics）、``ensemble``、``tta_summary``、``notes``。
    """
    batch_size = _check_batch_size(batch_size)
    root = _resolve_dir(models_dir)
    out_root = _resolve_dir(output_dir)
    loaded = load_models(models, root)
    if not loaded:
        raise FileNotFoundError(
            f"没有可用模型（目录：{_display_path(root)}）；"
            f"请先运行 `python -m digitrec.train --model {config.DEFAULT_MODEL}` 训练生成"
        )

    # ---- 测试集（全局固定 seed 的分层划分，测试集本身固定顺序）
    split = data.load_mnist_split(seed=config.SEED)
    x_test = np.asarray(split.x_test, dtype=np.float32)
    y_test = np.asarray(split.y_test, dtype=np.int64)
    if samples is not None:
        if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or int(samples) <= 0:
            raise ValueError(f"samples 应为正整数或 None，实际为 {samples!r}")
        take = min(int(samples), int(x_test.shape[0]))
        x_eval = np.ascontiguousarray(x_test[:take])
        y_eval = np.ascontiguousarray(y_test[:take], dtype=np.int64)
        samples_record: int | None = int(samples)
    else:
        x_eval = np.ascontiguousarray(x_test)
        y_eval = np.ascontiguousarray(y_test, dtype=np.int64)
        samples_record = None
    test_count = int(y_eval.shape[0])
    print(
        f"[eval] 测试样本 {test_count} 条，模型：{', '.join(loaded)}，batch_size={batch_size}",
        flush=True,
    )

    # ---- 1) 逐模型：干净准确率 / TTA / 复杂度 / 推理耗时
    order = {name: idx for idx, name in enumerate(config.MODEL_NAMES)}
    entries: list[dict[str, Any]] = []
    for name, model in loaded.items():
        recorded = _read_json(root / name / METRICS_FILENAME)
        clean = predict_accuracy(model, x_eval, y_eval, batch_size=batch_size, tta=False)
        profile: dict[str, Any] = dict(complexity.model_profile(model))
        profile["inference_ms"] = float(
            complexity.measure_inference_ms(model, warmup=INFERENCE_WARMUP, runs=INFERENCE_RUNS)
        )
        entry: dict[str, Any] = {
            "model": name,
            "display_name": _display_name(name, recorded),
            "test_accuracy": round(float(clean), 6),
            "test_accuracy_tta": None,
            "tta_gain": None,
            "stress": {},
            "stress_mean": None,
            "stress_min": None,
            "profile": profile,
            "training_metrics": _training_summary(recorded),
        }
        if do_tta:
            tta = predict_accuracy(model, x_eval, y_eval, batch_size=batch_size, tta=True)
            entry["test_accuracy_tta"] = round(float(tta), 6)
            entry["tta_gain"] = round(float(tta - clean), 6)
        entries.append(entry)

    # ---- 2) 压力测试：逐变换（惰性生成一个变体）评估所有模型，跨模型复用同一份变体
    if do_stress:
        stress_values: dict[str, dict[str, float]] = {name: {} for name in loaded}
        for tname, tx in iter_stress_transforms(x_eval, config.SEED):
            for name, model in loaded.items():
                acc = predict_accuracy(model, tx, y_eval, batch_size=batch_size, tta=False)
                stress_values[name][tname] = round(float(acc), 6)
            print(
                f"[stress] {tname}: "
                + "  ".join(f"{name}={stress_values[name][tname]:.4f}" for name in loaded),
                flush=True,
            )
        for entry in entries:
            values = stress_values[entry["model"]]
            entry["stress"] = values
            if values:
                entry["stress_mean"] = round(float(np.mean(list(values.values()))), 6)
                entry["stress_min"] = round(float(np.min(list(values.values()))), 6)

    # ---- 3) 打印每个模型进度（clean / tta / stress_mean）
    for entry in entries:
        print(
            f"[eval] {entry['model']} clean={entry['test_accuracy']:.4f} "
            f"tta={_fmt_opt(entry['test_accuracy_tta'], '.4f')} "
            f"stress_mean={_fmt_opt(entry['stress_mean'], '.4f')}",
            flush=True,
        )

    # ---- 4) 集成：按本次测得的 test_accuracy 降序取前 3（同分按注册顺序），软投票平均概率
    ranking = sorted(entries, key=lambda e: (-float(e["test_accuracy"]), order.get(e["model"], 99)))
    ensemble: dict[str, Any] | None = None
    if do_ensemble:
        members = [e["model"] for e in ranking[:ENSEMBLE_TOP_K]]
        ens_acc = float(ensemble_accuracy([loaded[m] for m in members], x_eval, y_eval, batch_size=batch_size))
        ens_rounded = round(ens_acc, 6)
        best_entry = ranking[0]
        ensemble = {
            "members": members,
            "ensemble_test_accuracy": ens_rounded,
            "best_single_model": best_entry["model"],
            "best_single_accuracy": best_entry["test_accuracy"],
            "absolute_gain": round(ens_rounded - float(best_entry["test_accuracy"]), 6),
        }
        print(
            f"[eval] ensemble({'+'.join(members)}) accuracy={ens_acc:.4f} "
            f"gain={ensemble['absolute_gain']:+.4f}",
            flush=True,
        )

    # ---- 5) TTA 摘要：最佳单模型（按干净准确率）上的 TTA 增益 + TTA 后最高模型
    tta_summary: dict[str, Any] | None = None
    if do_tta:
        best_entry = ranking[0]
        tta_entries = [e for e in entries if e["test_accuracy_tta"] is not None]
        best_tta = max(
            tta_entries,
            key=lambda e: (float(e["test_accuracy_tta"]), -order.get(e["model"], 99)),
        )
        tta_summary = {
            "best_model": best_entry["model"],
            "best_test_accuracy": best_entry["test_accuracy"],
            "best_test_accuracy_tta": best_entry["test_accuracy_tta"],
            "gain": best_entry["tta_gain"],
            "best_tta_model": best_tta["model"],
            "best_tta_accuracy": best_tta["test_accuracy_tta"],
        }

    # ---- 6) 口径备注（只写相对名称，不写本机路径）
    if samples_record is not None:
        sample_note = f"评估样本：MNIST 测试集前 {test_count} 张（samples={samples_record}），seed={config.SEED}。"
    else:
        sample_note = f"评估样本：MNIST 测试集全量 {test_count} 张，seed={config.SEED}。"
    notes = [
        sample_note,
        "准确率口径：模型输出概率 argmax 与标签比较；TTA 为 7 视图（原图 + 上/下/左/右各 1px 平移 + ±8° 旋转）"
        "平均概率后再 argmax。",
        "压力变体由固定种子确定性生成：" + "；".join(f"{k} = {v}" for k, v in STRESS_DESCRIPTIONS.items()) + "。",
        f"复杂度口径：参数量 = model.count_params()；MACs/FLOPs 为单样本前向逐层解析值（1 MAC = 2 FLOPs）；"
        f"推理耗时为 batch=1 单样本 CPU 前向，预热 {INFERENCE_WARMUP} 次后取 {INFERENCE_RUNS} 次中位数（ms）。",
    ]
    if not do_stress:
        notes.append("本次未执行压力测试（--no-stress），stress / stress_mean / stress_min 为空。")
    if not do_tta:
        notes.append("本次未执行 TTA 评估（--no-tta），test_accuracy_tta 为空。")
    if not do_ensemble:
        notes.append("本次未执行集成评估（--no-ensemble），ensemble 为空。")

    result: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": config.SEED,
        "samples": samples_record,
        "test_count": test_count,
        "batch_size": batch_size,
        "output_dir": _display_path(out_root),
        "models_dir": _display_path(root),
        "transforms": list(STRESS_TRANSFORMS) if do_stress else [],
        "transform_descriptions": dict(STRESS_DESCRIPTIONS) if do_stress else {},
        "models": entries,
        "ensemble": ensemble,
        "tta_summary": tta_summary,
        "notes": notes,
    }

    out_root = paths.ensure_dir(out_root)
    _write_json(out_root / "stress_metrics.json", result)
    write_reports(result, out_root, models_dir=root)
    return result


# ============================================================ 图表（matplotlib，200 dpi）
def _setup_matplotlib():
    """配置无界面 Agg 后端并尝试选中文字体；返回 ``(pyplot, zh_ok)``，缺中文字体时图上改用英文。"""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next((name for name in _ZH_FONT_CANDIDATES if name in installed), None)
    plt.rcParams["axes.unicode_minus"] = False
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    return plt, chosen is not None


def _tr(zh_ok: bool, zh: str, en: str) -> str:
    """按是否有中文字体选择中文 / 英文标题。"""
    return zh if zh_ok else en


def _plot_training_curves(
    entries: list[dict[str, Any]],
    history_root: Path,
    out_path: Path,
    plt: Any,
    zh_ok: bool,
) -> None:
    """每个有 ``history.json`` 的模型占一行两列（loss / accuracy），缺失的模型跳过并在总标题注明。"""
    histories: list[tuple[str, str, dict]] = []
    missing: list[str] = []
    for entry in entries:
        name = entry["model"]
        history = _read_json(Path(history_root) / name / "history.json")
        if isinstance(history, dict) and history.get("loss") and history.get("accuracy"):
            histories.append((name, str(entry.get("display_name") or name), history))
        else:
            missing.append(name)

    if not histories:
        fig, ax = plt.subplots(figsize=(9.0, 3.2))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            _tr(
                zh_ok,
                "未找到可用的 history.json，无法绘制训练曲线：" + "、".join(missing or ["（无模型）"]),
                "No history.json found for training curves: " + ", ".join(missing or ["(none)"]),
            ),
            ha="center",
            va="center",
            fontsize=11,
            wrap=True,
        )
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    n_rows = len(histories)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12.0, 2.9 * n_rows + 0.8), squeeze=False)
    for row_idx, (name, display, history) in enumerate(histories):
        loss = list(history.get("loss") or [])
        val_loss = list(history.get("val_loss") or [])
        acc = list(history.get("accuracy") or [])
        val_acc = list(history.get("val_accuracy") or [])
        ax_loss, ax_acc = axes[row_idx][0], axes[row_idx][1]

        ax_loss.plot(range(1, len(loss) + 1), loss, marker="o", ms=3, label=_tr(zh_ok, "训练损失", "train loss"))
        if val_loss:
            ax_loss.plot(
                range(1, len(val_loss) + 1), val_loss, marker="s", ms=3, label=_tr(zh_ok, "验证损失", "val loss")
            )
        ax_loss.set_title(_tr(zh_ok, f"{display}（{name}）损失曲线", f"{display} ({name}) loss"))
        ax_loss.set_xlabel("epoch")
        ax_loss.set_ylabel("loss")
        ax_loss.grid(alpha=0.3)
        ax_loss.legend(fontsize=8)

        ax_acc.plot(range(1, len(acc) + 1), acc, marker="o", ms=3, label=_tr(zh_ok, "训练准确率", "train acc"))
        if val_acc:
            ax_acc.plot(
                range(1, len(val_acc) + 1), val_acc, marker="s", ms=3, label=_tr(zh_ok, "验证准确率", "val acc")
            )
        ax_acc.set_title(_tr(zh_ok, f"{display}（{name}）准确率曲线", f"{display} ({name}) accuracy"))
        ax_acc.set_xlabel("epoch")
        ax_acc.set_ylabel("accuracy")
        ax_acc.grid(alpha=0.3)
        ax_acc.legend(fontsize=8)

    title = _tr(zh_ok, "训练曲线：loss / accuracy 随 epoch 变化", "Training curves: loss / accuracy per epoch")
    if missing:
        title += _tr(
            zh_ok,
            f"（缺少 history.json 未绘制：{', '.join(missing)}）",
            f" (missing history.json: {', '.join(missing)})",
        )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_accuracy_comparison(result: dict[str, Any], out_path: Path, plt: Any, zh_ok: bool) -> None:
    """各模型测试准确率柱状图（有 TTA 时并列对照），并画出集成准确率参考线。"""
    entries = [e for e in result.get("models", []) if isinstance(e, dict) and e.get("model")]
    fig, ax = plt.subplots(figsize=(max(8.0, 1.8 * len(entries) + 3.0), 5.2))
    if not entries:
        ax.axis("off")
        ax.text(0.5, 0.5, _tr(zh_ok, "暂无模型评估结果", "No model results"), ha="center", va="center")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    labels = [str(e.get("display_name") or e["model"]) for e in entries]
    clean = np.array([np.nan if e.get("test_accuracy") is None else float(e["test_accuracy"]) for e in entries])
    tta_vals = [e.get("test_accuracy_tta") for e in entries]
    has_tta = any(v is not None for v in tta_vals)
    tta = np.array([np.nan if v is None else float(v) for v in tta_vals])
    x = np.arange(len(labels))

    groups: list[tuple[Any, np.ndarray]] = []
    if has_tta:
        width = 0.36
        bars_clean = ax.bar(
            x - width / 2, clean, width, label=_tr(zh_ok, "测试准确率", "Test accuracy"), color="#3B7DD8"
        )
        bars_tta = ax.bar(
            x + width / 2, tta, width, label=_tr(zh_ok, "TTA 准确率", "TTA accuracy"), color="#F2A65A"
        )
        groups = [(bars_clean, clean), (bars_tta, tta)]
    else:
        bars_clean = ax.bar(
            x, clean, 0.55, label=_tr(zh_ok, "测试准确率", "Test accuracy"), color="#3B7DD8"
        )
        groups = [(bars_clean, clean)]

    for bars, values in groups:
        for bar, value in zip(bars, values):
            if np.isnan(value):
                continue
            ax.annotate(
                f"{value * 100:.2f}%",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
            )

    ens = result.get("ensemble")
    if isinstance(ens, dict) and ens.get("ensemble_test_accuracy") is not None:
        ens_acc = float(ens["ensemble_test_accuracy"])
        ax.axhline(
            ens_acc,
            color="#C0392B",
            linestyle="--",
            linewidth=1.4,
            label=_tr(zh_ok, f"集成准确率 {ens_acc * 100:.2f}%", f"Ensemble {ens_acc * 100:.2f}%"),
        )

    finite = np.concatenate([clean, tta])
    finite = finite[~np.isnan(finite)]
    if finite.size:
        bottom = max(0.0, float(finite.min()) - 0.05)
        ax.set_ylim(bottom, 1.04)
    else:
        ax.set_ylim(0.0, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15 if any(len(s) > 8 for s in labels) else 0, ha="right" if any(len(s) > 8 for s in labels) else "center", fontsize=9)
    ax.set_ylabel(_tr(zh_ok, "准确率", "Accuracy"))
    ax.set_title(_tr(zh_ok, "测试集准确率对比（普通 / TTA / 集成）", "Test accuracy comparison (plain / TTA / ensemble)"))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _count_text(value: Any) -> str:
    """大数字的人类可读形式（K / M / G），None → —。"""
    if value is None:
        return "—"
    v = float(value)
    for unit, scale in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= scale:
            return f"{v / scale:.2f} {unit}"
    return f"{v:.0f}"


def _plot_complexity_comparison(rows: list[dict[str, Any]], out_path: Path, plt: Any, zh_ok: bool) -> None:
    """参数量 / FLOPs / 推理耗时三个子图；数量级跨度大时用对数轴。"""
    labels = [str(r.get("display_name") or r["model"]) for r in rows]
    specs = (
        ("params_total", _tr(zh_ok, "参数量", "Parameters"), lambda v: f"{v:,.0f}", True),
        ("flops", _tr(zh_ok, "FLOPs（单样本）", "FLOPs (per sample)"), _count_text, True),
        ("inference_ms", _tr(zh_ok, "推理耗时（ms/样本）", "Inference latency (ms/sample)"), lambda v: f"{v:.3f}", False),
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    xs = np.arange(len(labels))
    for ax, (key, title, fmt, use_log) in zip(axes, specs):
        values = [np.nan if r.get(key) is None else float(r[key]) for r in rows]
        finite = [v for v in values if not np.isnan(v) and v > 0]
        for xi, value in enumerate(values):
            if np.isnan(value):
                continue
            ax.bar(xi, value, 0.6, color="#4C8CBF")
            ax.annotate(
                fmt(value),
                (xi, value),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
            )
        if use_log and finite:
            ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        _tr(zh_ok, "复杂度对比：参数量 / FLOPs / 推理耗时", "Complexity: parameters / FLOPs / latency"),
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_stress_heatmap(
    entries: list[dict[str, Any]], result: dict[str, Any], out_path: Path, plt: Any, zh_ok: bool
) -> None:
    """模型 × 变换 的准确率热力图（格内标注百分比）；未执行压力测试时输出说明图。"""
    transforms = list(result.get("transforms") or [])
    row_entries = [e for e in entries if isinstance(e.get("stress"), dict) and e["stress"]]
    if not transforms or not row_entries:
        fig, ax = plt.subplots(figsize=(9.0, 3.0))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            _tr(zh_ok, "本次未执行压力测试，无压力准确率热力图。", "Stress test was not run; no heatmap."),
            ha="center",
            va="center",
            fontsize=11,
        )
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    matrix = np.array(
        [
            [np.nan if e["stress"].get(t) is None else float(e["stress"][t]) for t in transforms]
            for e in row_entries
        ],
        dtype=float,
    )
    row_labels = [str(e.get("display_name") or e["model"]) for e in row_entries]
    fig, ax = plt.subplots(
        figsize=(max(11.0, 1.0 * len(transforms) + 4.0), max(3.2, 0.75 * len(row_labels) + 2.0))
    )
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#DDDDDD")
    finite = matrix[~np.isnan(matrix)]
    if finite.size:
        vmin, vmax = float(finite.min()), float(finite.max())
        if vmax - vmin < 1e-9:
            vmin, vmax = max(0.0, vmin - 0.01), min(1.0, vmax + 0.01)
    else:
        vmin, vmax = 0.0, 1.0
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(_tr(zh_ok, "准确率", "Accuracy"))
    ax.set_xticks(np.arange(len(transforms)))
    ax.set_xticklabels(transforms, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    mid = (vmin + vmax) / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                continue
            ax.text(
                j,
                i,
                f"{value * 100:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                # YlGnBu 色带：低值浅色 → 黑字，高值深色 → 白字
                color="white" if value >= mid else "black",
            )
    ax.set_title(_tr(zh_ok, "压力测试准确率（%，模型 × 变换）", "Stress accuracy (%, model x transform)"))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ============================================================ Markdown 报告
def _pct(value: Any, digits: int = 2) -> str:
    """0..1 准确率 → 百分比文本；None → —。"""
    return "—" if value is None else f"{float(value) * 100:.{digits}f}%"


def _pp(gain: Any) -> str:
    """准确率差值 → “±x.xx 个百分点”；None → —。"""
    return "—" if gain is None else f"{float(gain) * 100:+.2f} 个百分点"


def _render_stress_table(result: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    """Markdown 压力矩阵（行=模型，列=变换 + 均值/最低）。"""
    transforms = list(result.get("transforms") or [])
    if not transforms:
        return ["本次未执行压力测试（`--no-stress`）。"]
    lines = [
        "| 模型 | " + " | ".join(f"`{t}`" for t in transforms) + " | 均值 | 最低 |",
        "| --- | " + " | ".join("---:" for _ in transforms) + " | ---: | ---: |",
    ]
    by_model = {
        item["model"]: item
        for item in result.get("models", [])
        if isinstance(item, dict) and item.get("model")
    }
    for row in rows:
        item = by_model.get(row["model"], {})
        stress = item.get("stress") if isinstance(item.get("stress"), dict) else {}
        cells = [_pct(stress.get(t)) for t in transforms]
        lines.append(
            f"| {row.get('display_name') or row['model']}（`{row['model']}`） | "
            + " | ".join(cells)
            + f" | {_pct(row.get('stress_mean'))} | {_pct(row.get('stress_min'))} |"
        )
    lines.append("")
    lines.append(
        "变换说明："
        + "；".join(f"`{t}`：{STRESS_DESCRIPTIONS.get(t, '')}" for t in transforms)
        + "。"
    )
    return lines


def _build_conclusions(result: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    """根据评估数据自动生成结论要点（最佳模型、99.5% 目标、TTA/集成增益、鲁棒性、复杂度）。"""
    entries = [
        e
        for e in result.get("models", [])
        if isinstance(e, dict) and _is_number(e.get("test_accuracy"))
    ]
    if not entries:
        return ["暂无可用于结论的模型评估结果。"]
    order = {name: idx for idx, name in enumerate(config.MODEL_NAMES)}
    best = sorted(
        entries,
        key=lambda e: (-float(e["test_accuracy"]), order.get(e.get("model"), 99)),
    )[0]
    acc = float(best["test_accuracy"])
    lines = [
        f"最佳单模型：{best.get('display_name') or best['model']}（`{best.get('model')}`），"
        f"测试准确率 {_pct(acc)}（{result.get('test_count', '?')} 张测试图）。"
    ]
    if acc >= TARGET_ACCURACY:
        lines.append(f"准确率 {_pct(acc)} 已达到进阶目标 ≥99.5%（课程底线 99.0% 亦满足）。")
    elif acc >= BASELINE_ACCURACY:
        lines.append(f"准确率 {_pct(acc)} 达到课程底线 99.0%，但尚未达到进阶目标 99.5%。")
    else:
        lines.append(f"准确率 {_pct(acc)} 尚未达到课程底线 99.0%（进阶目标 99.5%）。")

    tta = result.get("tta_summary")
    if isinstance(tta, dict):
        lines.append(
            f"TTA（7 视图平均）：最佳单模型 `{tta.get('best_model')}` 准确率 "
            f"{_pct(tta.get('best_test_accuracy'))} → {_pct(tta.get('best_test_accuracy_tta'))}"
            f"（{_pp(tta.get('gain'))}）；TTA 后准确率最高的是 `{tta.get('best_tta_model')}`"
            f"（{_pct(tta.get('best_tta_accuracy'))}）。"
        )
    else:
        lines.append("TTA：本次未评估（`--no-tta`）。")

    ens = result.get("ensemble")
    if isinstance(ens, dict):
        members = " + ".join(ens.get("members", []))
        lines.append(
            f"集成（Top-{len(ens.get('members', []))} 软投票）：成员 {members}，准确率 "
            f"{_pct(ens.get('ensemble_test_accuracy'))}，相对最佳单模型 `{ens.get('best_single_model')}`"
            f"（{_pct(ens.get('best_single_accuracy'))}）提升 {_pp(ens.get('absolute_gain'))}。"
        )
    else:
        lines.append("集成：本次未评估（`--no-ensemble`）。")

    transforms = list(result.get("transforms") or [])
    if transforms:
        avg_by_t: dict[str, float] = {}
        for t in transforms:
            vals = [
                float(e["stress"][t])
                for e in entries
                if isinstance(e.get("stress"), dict) and _is_number(e["stress"].get(t))
            ]
            if vals:
                avg_by_t[t] = sum(vals) / len(vals)
        if avg_by_t:
            worst_t = min(avg_by_t, key=lambda t: avg_by_t[t])
            lines.append(
                f"压力测试：各模型平均准确率最低的变体是 `{worst_t}`（平均 {_pct(avg_by_t[worst_t])}），"
                f"共 {len(transforms)} 种确定性扰动（旋转 ±15°、平移 4px、缩放 0.8/1.2、笔画加粗/变细、高斯噪声）。"
            )
        robust = [e for e in entries if _is_number(e.get("stress_mean"))]
        if robust:
            top = max(robust, key=lambda e: (float(e["stress_mean"]), float(e["stress_min"])))
            fragile = min(robust, key=lambda e: (float(e["stress_min"]), float(e["stress_mean"])))
            lines.append(
                f"鲁棒性：压力均值最高的是 {top.get('display_name') or top.get('model')}"
                f"（`{top.get('model')}`，均值 {_pct(top.get('stress_mean'))}，最低 {_pct(top.get('stress_min'))}）；"
                f"单变体最低准确率最差的是 {fragile.get('display_name') or fragile.get('model')}"
                f"（`{fragile.get('model')}`，最低 {_pct(fragile.get('stress_min'))}）。"
            )
    else:
        lines.append("压力测试：本次未评估（`--no-stress`）。")

    with_params = [r for r in rows if r.get("params_total") is not None]
    if with_params:
        smallest = min(with_params, key=lambda r: r["params_total"])
        text = (
            f"复杂度：参数量最小的是 {smallest['display_name']}（`{smallest['model']}`，"
            f"{int(smallest['params_total']):,} 个参数）"
        )
        with_ms = [r for r in rows if r.get("inference_ms") is not None]
        if with_ms:
            fastest = min(with_ms, key=lambda r: r["inference_ms"])
            text += (
                f"；单样本推理最快的是 {fastest['display_name']}（`{fastest['model']}`，"
                f"{float(fastest['inference_ms']):.3f} ms）"
            )
        with_flops = [r for r in rows if r.get("flops") is not None]
        if with_flops:
            lightest = min(with_flops, key=lambda r: r["flops"])
            text += (
                f"；单样本计算量最小的是 {lightest['display_name']}（`{lightest['model']}`，"
                f"{int(lightest['flops']):,} FLOPs）"
            )
        lines.append(text + "。")
    return lines


def _render_markdown(result: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """渲染 ``comparison.md``：模型对比表、TTA/集成摘要、压力矩阵、图表链接、结论与备注。"""
    out: list[str] = []
    add = out.append
    add("# 手写数字识别 · 模型评估对比报告")
    add("")
    add(f"- 生成时间：{result.get('generated_at', '—')}")
    add(f"- 随机种子：{result.get('seed', config.SEED)}")
    add(f"- 评估样本：{result.get('test_count', '—')} 张（samples={result.get('samples')}）")
    add(f"- 批大小：{result.get('batch_size', '—')}")
    add("")
    add("## 1. 模型对比")
    add("")
    add("| 模型 | 测试准确率 | TTA 准确率 | 参数量 | MACs | FLOPs | 权重体积(MB) | 推理耗时(ms) | 压力均值 | 压力最低 |")
    add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        params = "—" if row.get("params_total") is None else f"{int(row['params_total']):,}"
        size_mb = "—" if row.get("size_mb") is None else f"{float(row['size_mb']):.2f}"
        ms = "—" if row.get("inference_ms") is None else f"{float(row['inference_ms']):.3f}"
        add(
            f"| {row.get('display_name') or row['model']}（`{row['model']}`） | "
            f"{_pct(row.get('test_accuracy'))} | {_pct(row.get('test_accuracy_tta'))} | {params} | "
            f"{_count_text(row.get('total_macs'))} | {_count_text(row.get('flops'))} | {size_mb} | {ms} | "
            f"{_pct(row.get('stress_mean'))} | {_pct(row.get('stress_min'))} |"
        )
    add("")
    add(
        "> 注：准确率为测试集 `argmax(概率)` 与标签一致的比例；权重体积按 1 MB = 1024×1024 字节计；"
        "MACs / FLOPs 为单样本前向逐层解析值（1 MAC = 2 FLOPs）；推理耗时为 batch=1 单样本 CPU 中位数。"
    )
    add("")
    add("## 2. TTA 与集成摘要")
    add("")
    tta = result.get("tta_summary")
    if isinstance(tta, dict):
        add(
            f"- **TTA（7 视图平均）**：最佳单模型 `{tta.get('best_model')}` 准确率 "
            f"{_pct(tta.get('best_test_accuracy'))} → {_pct(tta.get('best_test_accuracy_tta'))}"
            f"（{_pp(tta.get('gain'))}）；TTA 后最高为 `{tta.get('best_tta_model')}`"
            f"（{_pct(tta.get('best_tta_accuracy'))}）。"
        )
    else:
        add("- **TTA**：本次未启用（`--no-tta`）。")
    ens = result.get("ensemble")
    if isinstance(ens, dict):
        members = "、".join(f"`{m}`" for m in ens.get("members", []))
        add(
            f"- **集成（Top-{len(ens.get('members', []))} 软投票）**：成员 {members}；集成准确率 "
            f"{_pct(ens.get('ensemble_test_accuracy'))}，最佳单模型 `{ens.get('best_single_model')}` 为 "
            f"{_pct(ens.get('best_single_accuracy'))}，绝对提升 {_pp(ens.get('absolute_gain'))}。"
        )
    else:
        add("- **集成**：本次未启用（`--no-ensemble`）。")
    add("")
    add("## 3. 压力测试矩阵")
    add("")
    out.extend(_render_stress_table(result, rows))
    add("")
    add("## 4. 图表")
    add("")
    add("![训练曲线](training_curves.png)")
    add("")
    add("![测试准确率对比](accuracy_comparison.png)")
    add("")
    add("![复杂度对比](complexity_comparison.png)")
    add("")
    add("![压力测试准确率](stress_accuracy.png)")
    add("")
    add("## 5. 结论要点")
    add("")
    for line in _build_conclusions(result, rows):
        add(f"- {line}")
    add("")
    notes = result.get("notes")
    if isinstance(notes, list) and notes:
        add("## 6. 口径与备注")
        add("")
        for note in notes:
            add(f"- {note}")
        add("")
    text = "\n".join(out)
    return text if text.endswith("\n") else text + "\n"


# ============================================================ 报告写出（对外）
def write_reports(
    result: dict[str, Any], output_dir: Path, models_dir: Path | None = None
) -> dict[str, str]:
    """把评估结果写成报告文件：``<output_dir>/reports/`` 下的 JSON、Markdown 与 4 张 PNG。

    参数
    ----
    result : :func:`evaluate_all` 返回的结果 dict（或其等价结构）
    output_dir : 输出根目录（不存在会自动创建）；报告写入其 ``reports/`` 子目录
    models_dir : 训练历史 ``history.json`` 所在目录（默认 ``paths.ARTIFACTS_DIR``）；
        缺失 history 的模型在训练曲线图中跳过并在标题注明

    生成文件（均为 200 dpi PNG，``bbox_inches="tight"``）：
    ``comparison.json``（完整结果 + ``comparison_rows`` + ``charts``）、
    ``comparison.md``（中文表头表格 / TTA 与集成摘要 / 压力矩阵 / 结论）、
    ``training_curves.png``、``accuracy_comparison.png``、``complexity_comparison.png``、``stress_accuracy.png``。

    返回
    ----
    dict[str, str]：各产物的展示路径（相对仓库根；不在仓库内时为目录名 + 文件名）。
    """
    out_root = paths.ensure_dir(Path(output_dir))
    report_dir = paths.ensure_dir(out_root / "reports")
    history_root = _resolve_dir(models_dir)

    entries = [
        item
        for item in result.get("models", [])
        if isinstance(item, dict) and item.get("model")
    ]
    metrics_by_model = {item["model"]: item for item in entries}
    profile_by_model = {
        item["model"]: item["profile"] for item in entries if isinstance(item.get("profile"), dict)
    }
    rows = build_comparison_rows(metrics_by_model, stress_result=result, profile_by_model=profile_by_model)

    comparison_payload = dict(result)
    comparison_payload["comparison_rows"] = rows
    comparison_payload["charts"] = list(REPORT_CHARTS)
    _write_json(report_dir / "comparison.json", comparison_payload)

    plt, zh_ok = _setup_matplotlib()
    try:
        _plot_training_curves(entries, history_root, report_dir / "training_curves.png", plt, zh_ok)
        _plot_accuracy_comparison(result, report_dir / "accuracy_comparison.png", plt, zh_ok)
        _plot_complexity_comparison(rows, report_dir / "complexity_comparison.png", plt, zh_ok)
        _plot_stress_heatmap(entries, result, report_dir / "stress_accuracy.png", plt, zh_ok)
    finally:
        plt.close("all")

    (report_dir / "comparison.md").write_text(_render_markdown(result, rows), encoding="utf-8")
    written = {
        "comparison_json": _display_path(report_dir / "comparison.json"),
        "comparison_md": _display_path(report_dir / "comparison.md"),
    }
    for chart in REPORT_CHARTS:
        written[chart] = _display_path(report_dir / chart)
    return written


# ============================================================ 命令行入口
def _positive_int(text: str) -> int:
    """argparse 类型：正整数。"""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"应为正整数，实际为 {text!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"应为正整数，实际为 {value}")
    return value


def _models_arg(text: str) -> list[str]:
    """argparse 类型：逗号分隔的模型名列表（校验合法，按注册顺序去重）。"""
    try:
        return _normalize_model_names(text) or []
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _print_summary(result: dict[str, Any], out_root: Path) -> None:
    """CLI 最终摘要：逐模型指标表 + TTA/集成一行摘要 + 产物相对路径。"""
    entries = [e for e in result.get("models", []) if isinstance(e, dict)]
    print("=" * 108)
    print(f"评估汇总（测试样本 {result.get('test_count', '?')} 张，seed={result.get('seed', config.SEED)}）")
    print("-" * 108)
    print(
        f"{'模型':<12}{'clean':>9}{'TTA':>9}{'压力均值':>11}{'压力最低':>11}"
        f"{'参数量':>12}{'FLOPs':>13}{'耗时ms':>10}"
    )
    for entry in entries:
        profile = entry.get("profile") if isinstance(entry.get("profile"), dict) else {}
        params = profile.get("params_total")
        flops = profile.get("flops")
        ms = profile.get("inference_ms")
        print(
            f"{str(entry.get('model', '?')):<12}"
            f"{_pct(entry.get('test_accuracy')):>9}"
            f"{_pct(entry.get('test_accuracy_tta')):>9}"
            f"{_pct(entry.get('stress_mean')):>11}"
            f"{_pct(entry.get('stress_min')):>11}"
            f"{('—' if params is None else f'{int(params):,}'):>12}"
            f"{_count_text(flops):>13}"
            f"{('—' if ms is None else f'{float(ms):.3f}'):>10}"
        )
    ens = result.get("ensemble")
    if isinstance(ens, dict):
        print(
            f"[集成] {'+'.join(ens.get('members', []))}: accuracy={_pct(ens.get('ensemble_test_accuracy'))} "
            f"best_single={ens.get('best_single_model')}({_pct(ens.get('best_single_accuracy'))}) "
            f"gain={_pp(ens.get('absolute_gain'))}"
        )
    tta = result.get("tta_summary")
    if isinstance(tta, dict):
        print(
            f"[TTA] best_model={tta.get('best_model')}: {_pct(tta.get('best_test_accuracy'))} -> "
            f"{_pct(tta.get('best_test_accuracy_tta'))} ({_pp(tta.get('gain'))})"
        )
    print("-" * 108)
    print(f"[产物] {_display_path(out_root / 'stress_metrics.json')}")
    print(
        f"[报告] {_display_path(out_root / 'reports' / 'comparison.json')}  "
        f"{_display_path(out_root / 'reports' / 'comparison.md')}"
    )
    print("[图表] " + "  ".join(_display_path(out_root / "reports" / name) for name in REPORT_CHARTS))
    print("=" * 108)


def main(argv: list[str] | None = None) -> int:
    """CLI：``python -m digitrec.evaluate [--models cnn,minivgg] [--samples 10000]``；成功返回 0，失败返回 1。"""
    parser = argparse.ArgumentParser(
        prog="python -m digitrec.evaluate",
        description="评估手写数字识别模型：测试准确率、TTA / 集成增益、压力测试、复杂度与图表报告",
    )
    parser.add_argument("--models", type=_models_arg, default=None, help="逗号分隔的模型名（默认全部已有权重的模型）")
    parser.add_argument(
        "--samples",
        type=_positive_int,
        default=DEFAULT_SAMPLES,
        help=f"测试集评估条数（默认 {DEFAULT_SAMPLES}，即全量）",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=EVAL_BATCH_SIZE,
        help=f"推理批大小（默认 {EVAL_BATCH_SIZE}）",
    )
    parser.add_argument("--no-stress", action="store_true", help="跳过压力测试")
    parser.add_argument("--no-tta", action="store_true", help="跳过 TTA 评估")
    parser.add_argument("--no-ensemble", action="store_true", help="跳过集成评估")
    parser.add_argument("--models-dir", type=Path, default=None, help="模型产物根目录（默认 artifacts/）")
    parser.add_argument("--output-dir", type=Path, default=None, help="评估产物输出目录（默认 artifacts/）")
    args = parser.parse_args(argv)

    try:
        result = evaluate_all(
            models=args.models,
            samples=args.samples,
            batch_size=args.batch_size,
            do_stress=not args.no_stress,
            do_tta=not args.no_tta,
            do_ensemble=not args.no_ensemble,
            models_dir=args.models_dir,
            output_dir=args.output_dir,
        )
    except Exception as exc:  # CLI 不裸抛异常：中文错误提示 + 非零退出码
        print(f"[错误] 评估失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    out_root = Path(args.output_dir) if args.output_dir is not None else paths.ARTIFACTS_DIR
    _print_summary(result, out_root)
    return 0


__all__ = [
    "EVAL_BATCH_SIZE",
    "REPORT_CHARTS",
    "STRESS_DESCRIPTIONS",
    "STRESS_TRANSFORMS",
    "build_comparison_rows",
    "ensemble_accuracy",
    "ensemble_probs",
    "evaluate_all",
    "iter_stress_transforms",
    "load_models",
    "main",
    "predict_accuracy",
    "stress_transforms",
    "write_reports",
]


if __name__ == "__main__":
    raise SystemExit(main())
