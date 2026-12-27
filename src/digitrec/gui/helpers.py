"""GUI 纯逻辑辅助函数：不导入 tkinter，便于单元测试。

包含：推理模式标签互转、置信度 / 状态栏 / 历史文本格式化、用户样本保存、
预处理步骤的挑选 / 缩略图渲染、模型下拉文案等。
"""
from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .. import config, paths

# ============================================================ 模式标签
# 模式键（infer.MODES）→ 界面中文标签（顺序即界面下拉顺序）
MODE_LABELS: dict[str, str] = {
    "single": "单模型",
    "tta": "TTA 多视图",
    "ensemble": "集成 Top-3",
}
_LABEL_TO_MODE: dict[str, str] = {label: mode for mode, label in MODE_LABELS.items()}

# 预处理步骤缩略图类型：(短标题, 64×64 灰度 PIL 图)
StepThumb = tuple[str, Image.Image]


def label_to_mode(label: str) -> str:
    """界面中文标签 → 模式键（也接受已经是模式键的字符串）；未知值抛 ValueError。"""
    if label in _LABEL_TO_MODE:
        return _LABEL_TO_MODE[label]
    if label in MODE_LABELS:
        return label
    raise ValueError(f"未知的推理模式标签 {label!r}，可选值：{'、'.join(MODE_LABELS.values())}")


def mode_to_label(mode: str) -> str:
    """模式键 → 界面中文标签；未知模式抛 ValueError。"""
    if mode in MODE_LABELS:
        return MODE_LABELS[mode]
    raise ValueError(f"未知的推理模式 {mode!r}，可选值：{'、'.join(MODE_LABELS)}")


# ============================================================ 文本格式化
def _safe_float(value: Any, default: float = 0.0) -> float:
    """尽力转成有限浮点数，失败或非有限值返回 default。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def format_confidence(p: float) -> str:
    """置信度概率 → 百分比文本（如 99.23%），输入限幅到 [0, 1]，非有限值按 0 处理。"""
    value = _safe_float(p, 0.0)
    value = min(1.0, max(0.0, value))
    return f"{value:.2%}"


def _shorten(text: str, limit: int) -> str:
    """超长文本截断并以省略号结尾（截断处去掉尾部空白）。"""
    if limit <= 1 or len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def format_history_entry(index: int, digit: int, confidence: float, mode: str, model_name: str = "") -> str:
    """历史记录行文本：``#序号 数字 X · 置信度 · 模式[ · 模型]``（mode 可为模式键或中文标签）。"""
    label = MODE_LABELS.get(mode, mode)
    model_part = f" · {_shorten(str(model_name), 20)}" if model_name else ""
    return f"#{index} 数字 {digit} · {format_confidence(confidence)} · {label}{model_part}"


def summarize_prediction(result: Any) -> str:
    """把推理结果整理成状态栏摘要：数字 / 置信度 / 耗时 / 模型 / 模式。"""
    mode = str(getattr(result, "mode", "") or "")
    mode_label = MODE_LABELS.get(mode, mode or "未知")
    model = str(getattr(result, "model_name", "") or "未知")
    elapsed = _safe_float(getattr(result, "elapsed_ms", 0.0), 0.0)
    tail = f"耗时 {elapsed:.1f} ms · 模型 {model} · 模式 {mode_label}"
    digit = getattr(result, "digit", -1)
    if getattr(result, "is_empty", False) or not isinstance(digit, (int, np.integer)) or digit < 0:
        return f"未检测到数字（空白图） · {tail}"
    confidence = format_confidence(getattr(result, "confidence", 0.0))
    return f"数字 {int(digit)} · 置信度 {confidence} · {tail}"


def describe_error(exc: BaseException) -> str:
    """把异常整理成单行中文提示（压缩换行与多余空白，限制长度）。"""
    message = str(exc).strip() or exc.__class__.__name__
    message = " ".join(message.split())
    return _shorten(message, 400)


def trim_history(items: Sequence[Any], limit: int = 8) -> list[Any]:
    """截取最近的 ``limit`` 条历史（约定列表最新在前，返回新列表）。"""
    if limit <= 0:
        return []
    return list(items)[:limit]


def format_model_option(name: str, accuracy: float | None = None) -> str:
    """模型下拉选项文案：``cnn · 99.4%``；无准确率时只显示模型名。"""
    if accuracy is None:
        return name
    value = _safe_float(accuracy, float("nan"))
    if not math.isfinite(value):
        return name
    value = min(1.0, max(0.0, value))
    return f"{name} · {value * 100:.1f}%"


def pick_default_model(available: Sequence[str], preferred: str = config.DEFAULT_MODEL) -> str:
    """从可用模型里选默认模型：优先 preferred，其次第一个可用模型，都没有返回空串。"""
    names = list(available)
    if not names:
        return ""
    if preferred in names:
        return preferred
    return names[0]


def relative_display_path(path: str | Path, base: str | Path | None = None) -> str:
    """把路径转成相对项目根的 POSIX 字符串（用于界面显示，不暴露盘符 / 绝对路径）。

    不在 ``base`` 之下时只返回文件名。
    """
    target = Path(path)
    root = Path(paths.PROJECT_ROOT if base is None else base)
    try:
        return target.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return target.name


# ============================================================ 用户样本保存
def _validate_label(label: Any) -> int:
    """校验标签为 0~9 的整数（拒绝 bool / 浮点 / 字符串），否则抛 ValueError。"""
    if isinstance(label, bool) or not isinstance(label, (int, np.integer)):
        raise ValueError(f"样本标签必须为 0~9 的整数，收到 {label!r}")
    value = int(label)
    if not 0 <= value <= 9:
        raise ValueError(f"样本标签必须在 0~9 之间，收到 {value}")
    return value


def _to_uint8_28(image28: Any) -> np.ndarray:
    """校验 28×28 图像并统一转成 uint8：值域 [0, 1] 自动放大到 [0, 255]，越界 / NaN 抛 ValueError。"""
    arr = np.asarray(image28)
    if arr.ndim == 3 and arr.shape[-1] == 1:  # 允许 (28, 28, 1) 的单通道输入
        arr = arr[..., 0]
    if arr.shape != (config.IMAGE_SIZE, config.IMAGE_SIZE):
        raise ValueError(f"图像形状应为 28×28，实际为 {arr.shape}")
    try:
        data = arr.astype(np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"图像像素无法转换为数值：{exc}") from exc
    if not np.isfinite(data).all():
        raise ValueError("图像像素包含 NaN 或无穷大，无法保存")
    low, high = float(data.min()), float(data.max())
    if low < 0.0 or high > 255.0:
        raise ValueError(f"图像像素值域应为 [0, 1] 或 [0, 255]，实际范围 [{low:.4g}, {high:.4g}]")
    if high <= 1.0:  # 值域 [0, 1]（如预处理输出的 float 图）→ 放大到 0~255
        data = data * 255.0
    return np.clip(np.rint(data), 0, 255).astype(np.uint8)


def save_user_sample(image28: Any, label: int, base_dir: str | Path | None = None) -> Path:
    """把 28×28 样本按标签保存为 PNG，返回保存后的路径。

    - ``image28``：形状 (28, 28)（或 (28, 28, 1)），值域 [0, 1] 或 [0, 255]，统一存为 uint8 灰度 PNG；
    - ``label``：真实标签 0~9，保存到 ``<base_dir>/<label>/``，``base_dir`` 默认 ``paths.USER_SAMPLES_DIR``；
    - 文件名 ``YYYYMMDD-HHMMSS-mmm.png``，同毫秒冲突时追加 ``-1``、``-2``… 保证不覆盖。
    """
    value = _validate_label(label)
    pixels = _to_uint8_28(image28)
    root = Path(paths.USER_SAMPLES_DIR if base_dir is None else base_dir)
    target_dir = root / str(value)
    target_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    stamp = f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}"
    candidate = target_dir / f"{stamp}.png"
    suffix = 1
    while candidate.exists():
        candidate = target_dir / f"{stamp}-{suffix}.png"
        suffix += 1
    Image.fromarray(pixels).save(candidate, format="PNG")  # (28, 28) uint8 自动为 "L" 模式
    return candidate


# ============================================================ 预处理步骤展示
_STEP_PREFIX = re.compile(r"^\s*\d+\.\s*")
_STEP_SEPARATORS = ("（", "(", "：", ":")


def short_step_name(name: str, max_len: int = 6) -> str:
    """把预处理步骤名压缩成缩略图小标题：去掉序号、括号 / 冒号后的说明，超长截断加省略号。"""
    text = _STEP_PREFIX.sub("", str(name)).strip()
    for sep in _STEP_SEPARATORS:
        if sep in text:
            text = text.split(sep, 1)[0].strip()
    if not text:
        text = str(name).strip()
    return _shorten(text, max_len)


def pick_steps(steps: Sequence[Any], limit: int = 6) -> list[Any]:
    """从预处理步骤中挑选至多 ``limit`` 个关键步骤（等间隔抽样，恒含首尾）；不修改入参。"""
    items = list(steps)
    if limit <= 0:
        return []
    if len(items) <= limit:
        return items
    if limit == 1:
        return [items[-1]]
    indices = sorted({int(round(i * (len(items) - 1) / (limit - 1))) for i in range(limit)})
    return [items[i] for i in indices]


def render_step_thumbnail(image: Any, size: int = 64) -> Image.Image:
    """把预处理步骤图（uint8 / 0..1 浮点，任意尺寸）渲染成 ``size×size`` 灰度缩略图。

    - 放大（如 28×28 → 64×64）用最近邻，保持像素块清晰；
    - 缩小（如 224×224 → 64×64）用 LANCZOS；
    - 非正方形步骤（如裁剪后的外接框）等比缩放后居中贴在 ``size×size`` 画布上，底色按原图明暗取白 / 黑。
    """
    side = max(8, int(size))
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        return Image.new("L", (side, side), 0)
    if arr.dtype != np.uint8:
        data = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if float(data.max()) <= 1.0:
            data = data * 255.0
        arr = np.clip(np.rint(data), 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    pil = Image.fromarray(arr)  # (H, W) uint8 自动得到 "L" 模式
    width, height = pil.size
    scale = min(side / float(width), side / float(height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resample = Image.Resampling.NEAREST if scale >= 1.0 else Image.Resampling.LANCZOS
    resized = pil if (new_w, new_h) == (width, height) else pil.resize((new_w, new_h), resample)
    fill = 255 if float(arr.mean()) > 127.0 else 0
    canvas = Image.new("L", (side, side), fill)
    canvas.paste(resized, ((side - new_w) // 2, (side - new_h) // 2))
    return canvas


__all__ = [
    "MODE_LABELS",
    "StepThumb",
    "describe_error",
    "format_confidence",
    "format_history_entry",
    "format_model_option",
    "label_to_mode",
    "mode_to_label",
    "pick_default_model",
    "pick_steps",
    "relative_display_path",
    "render_step_thumbnail",
    "save_user_sample",
    "short_step_name",
    "summarize_prediction",
    "trim_history",
]
