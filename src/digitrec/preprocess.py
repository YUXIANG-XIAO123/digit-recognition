"""单图预处理：把手绘 / 上传的图片转换为 MNIST 风格 28×28 输入（纯 Pillow + NumPy，不依赖 TensorFlow）。

流水线（对应 docs/02-architecture.md 第 4 节）：
    1. 转灰度 ``L``（支持 PIL.Image 与 numpy 数组，灰度 / RGB / RGBA 透明背景 / 任意尺寸）；
    2. 自动极性：用 Otsu 阈值把像素分成暗/亮两类，看图像四周边框主要落在哪一类——
       边框偏暗说明是“黑底白字”（笔画亮），反色成“白底黑字”中间表示；
       边框偏亮说明本来就是“白底黑字”，保持不变；
    3. 阈值化求前景掩码（对中间表示再做一次 Otsu，暗像素 = 笔画），并去掉孤立噪点；
    4. 取前景外接框裁剪（无前景 → 返回全零 28×28 并标记 is_empty=True）；
    5. 等比缩放到最长边 20 像素（LANCZOS）；
    6. 嵌入 28×28 黑色画布；
    7. 按前景质心平移，使质心落到画布 (14, 14)（四舍五入，越界部分裁剪丢弃，不越界）；
    8. 归一化到 [0, 1]：最终输出为“黑底白字”，笔画接近 1、背景为 0，与 MNIST 约定一致。

注意极性有两处“反”：
    - 步骤 2 把原图统一成“白底黑字”的中间表示（背景亮、笔画暗）；
    - 步骤 3/4 之后用 ``ink = 255 - work`` 再转成“黑底白字”的墨迹强度图，并配合前景掩码只保留笔画，
      所以最终输出中数字是亮色。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

import numpy as np
from PIL import Image, ImageOps

from .config import IMAGE_SIZE

# 输入图像类型：PIL 图像或 numpy 数组（uint8 灰度 / 彩色，任意尺寸）
ImageInput = Union[Image.Image, np.ndarray]

# 预处理关键参数
CANVAS = IMAGE_SIZE  # 28
TARGET_BOX = 20  # 数字主体最长边缩放到 20 像素（四周各留约 4 像素）
CENTER_TARGET = 14.0  # 质心目标位置（画布 0..27 索引中靠近几何中心的整数坐标）
MIN_NEIGHBORS = 2  # 3×3 邻域内至少要有几个前景像素才保留（去掉孤立/两像素噪点，保留细笔画）
_RESAMPLE = Image.Resampling.LANCZOS
_EMPTY_IMAGE = np.zeros((CANVAS, CANVAS), dtype=np.float32)

# TTA（测试时增强）视图参数
TTA_SHIFT_PX = 1  # 平移视图的像素数
TTA_ROTATION_DEG = 8.0  # 旋转视图的角度（±8°）


@dataclass
class PreprocessResult:
    """预处理结果。

    属性
    ----
    image : np.ndarray
        28×28 float32、值域 [0, 1] 的模型输入（黑底白字：笔画亮、背景 0）。
    steps : list[tuple[str, np.ndarray]]
        每一步的预览图：``(步骤名称, uint8 数组)``，按流水线顺序排列，供 GUI / 报告展示。
        未请求步骤时为空列表。
    is_empty : bool
        原图中没有检测到有效前景（空白图 / 噪声过小）时为 True，此时 ``image`` 为全零。
    """

    image: np.ndarray
    steps: list[tuple[str, np.ndarray]] = field(default_factory=list)
    is_empty: bool = False


# ============================================================ 输入归一：任意图像 → 灰度 uint8
def _flatten_rgba_to_gray(rgba: np.ndarray) -> np.ndarray:
    """RGBA 图像 → 灰度 (H, W) uint8：把透明区域视为背景，按不透明像素的明暗自动选背景填充色。

    - 不透明像素整体偏暗（如透明底 + 黑色手写笔画）→ 透明区域填白（255）；
    - 不透明像素整体偏亮（如透明底 + 白色笔画）→ 透明区域填黑（0），后续自动极性会再处理；
    - 半透明边缘按 alpha 线性混合，保留抗锯齿过渡；
    - 整张图全透明 → 视为空白图（返回全白，后续判定为 is_empty）。
    """
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    gray = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float32)  # (H, W, 3) uint8 自动识别为 RGB
    opaque = alpha >= 0.5
    if not bool(opaque.any()):
        return np.full(gray.shape, 255, dtype=np.uint8)
    fill = 0.0 if float(gray[opaque].mean()) > 127.0 else 255.0
    out = gray * alpha + fill * (1.0 - alpha)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _ndarray_to_gray(array: np.ndarray) -> np.ndarray:
    """把 numpy 数组统一成 (H, W) 的 uint8 灰度图。"""
    arr = np.asarray(array)
    if arr.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    # 先统一 dtype 到 uint8（浮点：0..1 视为已归一化，否则按 0..255 取整）
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.floating):
        a = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if float(a.max()) <= 1.0:
            a = a * 255.0
        arr = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return np.ascontiguousarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"不支持的图像数组维度：{arr.shape}（应为 (H, W)、(H, W, 1)、(H, W, 3) 或 (H, W, 4)）")

    channels = arr.shape[2]
    if channels == 1:
        return np.ascontiguousarray(arr[:, :, 0])
    if channels == 3:
        rgb = Image.fromarray(np.ascontiguousarray(arr))  # (H, W, 3) uint8 自动识别为 RGB
        return np.asarray(rgb.convert("L"), dtype=np.uint8)
    if channels == 4:
        return _flatten_rgba_to_gray(arr)
    if channels == 2:  # 灰度 + Alpha
        gray = arr[:, :, 0]
        alpha = arr[:, :, 1]
        rgba = np.dstack([gray, gray, gray, alpha])
        return _flatten_rgba_to_gray(rgba)
    raise ValueError(f"不支持的图像通道数：{channels}（应为 1、3 或 4）")


def _to_gray_array(image: ImageInput) -> np.ndarray:
    """把 PIL.Image 或 numpy 数组统一转换为 (H, W) uint8 灰度数组。"""
    if isinstance(image, Image.Image):
        img = image
        try:
            img = ImageOps.exif_transpose(img)  # 手机照片的 EXIF 方向校正
        except Exception:
            pass
        has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
        if has_alpha:
            rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
            return _flatten_rgba_to_gray(rgba)
        return np.asarray(img.convert("L"), dtype=np.uint8)
    if isinstance(image, np.ndarray):
        return _ndarray_to_gray(image)
    raise TypeError(f"不支持的图像类型 {type(image).__name__}：仅支持 PIL.Image.Image 或 numpy.ndarray")


# ============================================================ 阈值与掩码工具
def _otsu_threshold(gray: np.ndarray) -> int:
    """Otsu 最大类间方差阈值：返回 t，约定像素 ``<= t`` 为暗类（前景候选），``> t`` 为亮类。

    对常量图（直方图只有一个灰度级）无法分出两类，返回 0。
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0:
        return 0
    prob = hist / total
    levels = np.arange(256, dtype=np.float64)
    omega = np.cumsum(prob)  # 暗类累计概率
    mu = np.cumsum(prob * levels)  # 暗类累计均值
    mu_total = mu[-1]
    denom = omega * (1.0 - omega)
    sigma_between = np.zeros(256, dtype=np.float64)
    valid = denom > 1e-12
    sigma_between[valid] = (mu_total * omega[valid] - mu[valid]) ** 2 / denom[valid]
    return int(np.argmax(sigma_between))


def _is_dark_background(gray: np.ndarray) -> bool:
    """判断原图是否为“黑底白字”（暗背景、亮笔画）。

    做法：Otsu 把像素分成暗/亮两类，统计图像四周一圈边框像素落入暗类的比例，
    比例过半说明背景是暗的。只依赖边框像素，对居中的数字 / 文字主体不敏感。
    """
    h, w = gray.shape
    ring = max(1, min(h, w) // 32)  # 边框厚度：小图 1 像素，大图按比例加厚
    border = np.concatenate(
        [
            gray[:ring, :].ravel(),
            gray[h - ring :, :].ravel(),
            gray[:, :ring].ravel(),
            gray[:, w - ring :].ravel(),
        ]
    )
    threshold = _otsu_threshold(gray)
    dark_ratio = float((border <= threshold).mean())
    return dark_ratio > 0.5


def _neighbor_count(mask: np.ndarray) -> np.ndarray:
    """统计每个前景像素在 3×3 邻域（不含自身）内的前景邻居个数。"""
    p = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    return (
        p[:-2, :-2]
        + p[:-2, 1:-1]
        + p[:-2, 2:]
        + p[1:-1, :-2]
        + p[1:-1, 2:]
        + p[2:, :-2]
        + p[2:, 1:-1]
        + p[2:, 2:]
    )


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    """去掉孤立噪点：3×3 邻域前景邻居少于 MIN_NEIGHBORS 的像素视为噪点。

    孤立单像素（邻居 0）和两像素小点（邻居 1）会被清掉；
    细笔画（哪怕只有 1 像素宽）内部像素至少有两个邻居，因此能保留。
    """
    return mask & (_neighbor_count(mask) >= MIN_NEIGHBORS)


def _paste_clipped(canvas: np.ndarray, patch: np.ndarray, top: int, left: int) -> None:
    """把 patch 贴到 canvas 的 (top, left) 位置（原地修改）；超出画布的部分直接裁掉，不越界。"""
    ch, cw = canvas.shape
    ph, pw = patch.shape
    y0, x0 = max(top, 0), max(left, 0)  # 目标区域左上角（画布坐标）
    y1, x1 = min(top + ph, ch), min(left + pw, cw)  # 目标区域右下角（开区间）
    if y1 <= y0 or x1 <= x0:
        return
    sy0, sx0 = y0 - top, x0 - left  # 对应 patch 内的起始位置
    canvas[y0:y1, x0:x1] = patch[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]


def _round_half_up(value: float) -> int:
    """四舍五入取整（避免 Python round 的“银行家舍入”在 .5 处结果不直观）。"""
    return int(np.floor(value + 0.5))


# ============================================================ 主流水线
def _run_pipeline(image: ImageInput, keep_steps: bool) -> PreprocessResult:
    """执行完整预处理流水线；keep_steps=True 时收集每一步的 uint8 预览图。"""
    steps: list[tuple[str, np.ndarray]] = []

    def add_step(name: str, preview: np.ndarray) -> None:
        if keep_steps:
            steps.append((name, np.ascontiguousarray(preview, dtype=np.uint8)))

    # ---- 1) 灰度化
    gray = _to_gray_array(image)
    if gray.size == 0:
        add_step("空图：输入尺寸为 0，输出全零 28×28", np.zeros((CANVAS, CANVAS), dtype=np.uint8))
        return PreprocessResult(image=_EMPTY_IMAGE.copy(), steps=steps, is_empty=True)
    add_step("1. 灰度输入", gray)

    # ---- 2) 自动极性：统一成“白底黑字”中间表示（背景亮、笔画暗）
    inverted = _is_dark_background(gray)
    work = (255 - gray).astype(np.uint8) if inverted else gray
    add_step(
        "2. 自动极性：" + ("检测到黑底白字，已反色为白底黑字" if inverted else "检测到白底黑字，保持不变"),
        work,
    )

    # ---- 3) 阈值化前景掩码（“白底黑字”表示中，暗像素 = 笔画前景）
    fg_threshold = _otsu_threshold(work)
    mask = work <= fg_threshold
    mask = _clean_mask(mask)
    add_step("3. 前景掩码（Otsu 阈值 + 去除孤立噪点）", mask.astype(np.uint8) * 255)

    min_area = max(3, mask.size // 50000)  # 最小前景面积：过滤极小噪点团
    if int(mask.sum()) < min_area:
        add_step("4. 未检测到有效前景：输出全零 28×28", np.zeros((CANVAS, CANVAS), dtype=np.uint8))
        return PreprocessResult(image=_EMPTY_IMAGE.copy(), steps=steps, is_empty=True)

    # ---- 4) 取墨迹强度图并裁剪到前景外接框
    # ink = 255 - work：黑底白字（笔画亮、背景暗），与最终 MNIST 约定一致；再用掩码清零背景
    ink = (255 - work).astype(np.uint8)
    ink = np.where(mask, ink, np.uint8(0)).astype(np.uint8)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    crop = ink[r0:r1, c0:c1]

    # 对比度归一化：让掩码内最亮的笔画像素达到 255（深灰笔画也能在输出中接近 1）
    peak = int(crop.max())
    if peak <= 0:  # 理论上不会发生（mask 非空且 ink 在 mask 内至少为 255 - fg_threshold > 0）
        add_step("4. 未检测到有效前景：输出全零 28×28", np.zeros((CANVAS, CANVAS), dtype=np.uint8))
        return PreprocessResult(image=_EMPTY_IMAGE.copy(), steps=steps, is_empty=True)
    crop_scaled = np.clip(crop.astype(np.float32) * (255.0 / float(peak)), 0.0, 255.0)
    crop_u8 = np.rint(crop_scaled).astype(np.uint8)
    add_step(f"4. 外接框裁剪（{c1 - c0}×{r1 - r0} 像素）", crop_u8)

    # ---- 5) 等比缩放：最长边缩放到 TARGET_BOX(20) 像素，短边按比例（至少 1 像素）
    crop_h, crop_w = crop_u8.shape
    scale = TARGET_BOX / float(max(crop_h, crop_w))
    if crop_h >= crop_w:
        new_h, new_w = TARGET_BOX, max(1, int(round(crop_w * scale)))
    else:
        new_h, new_w = max(1, int(round(crop_h * scale))), TARGET_BOX
    patch = np.asarray(
        Image.fromarray(crop_u8).resize((new_w, new_h), _RESAMPLE), dtype=np.uint8
    )
    # 二次对比度归一化：细笔画在大图上缩小后峰值会被抗锯齿“摊薄”（如 1px 线降到 0.3 以下），
    # 这里把缩放后 patch 的最大亮度拉回 255，让细笔画在最终 28×28 中同样接近 1；
    # 常规粗笔画缩放后峰值本就是 255，不受影响。
    patch_f = patch.astype(np.float32)
    patch_peak = float(patch_f.max())
    if patch_peak > 0.0:
        patch = np.clip(np.rint(patch_f * (255.0 / patch_peak)), 0, 255).astype(np.uint8)
    add_step(f"5. 等比缩放（最长边 {TARGET_BOX} 像素 → {new_w}×{new_h}）", patch)

    # ---- 6) 嵌入 28×28 黑色画布（先按外接框居中放置）
    top = (CANVAS - new_h) // 2
    left = (CANVAS - new_w) // 2
    canvas_bbox = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    _paste_clipped(canvas_bbox, patch, top, left)
    add_step(f"6. 嵌入 {CANVAS}×{CANVAS} 黑色画布（外接框居中）", canvas_bbox.copy())

    # ---- 7) 按前景质心平移，使质心落到 (CENTER_TARGET, CENTER_TARGET) = (14, 14)
    weights = patch.astype(np.float32)  # 以笔画亮度作为权重计算质心
    total_weight = float(weights.sum())
    if total_weight > 0:
        row_idx = np.arange(new_h, dtype=np.float32)[:, None]
        col_idx = np.arange(new_w, dtype=np.float32)[None, :]
        centroid_y = float((weights * row_idx).sum() / total_weight) + top
        centroid_x = float((weights * col_idx).sum() / total_weight) + left
        shift_y = _round_half_up(CENTER_TARGET - centroid_y)
        shift_x = _round_half_up(CENTER_TARGET - centroid_x)
    else:
        shift_y = shift_x = 0
    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    _paste_clipped(canvas, patch, top + shift_y, left + shift_x)  # 越界部分自动裁掉
    add_step(f"7. 按前景质心居中（平移 dx={shift_x}, dy={shift_y}）", canvas.copy())

    # ---- 8) 归一化到 [0, 1]（黑底白字：笔画亮、背景 0），并给出 8 倍放大预览
    result_image = np.ascontiguousarray(canvas.astype(np.float32) / 255.0)
    preview = np.repeat(np.repeat(canvas, 8, axis=0), 8, axis=1)  # 224×224 最近邻放大
    add_step("8. 最终 28×28 输入（8 倍放大预览，黑底白字）", preview)

    return PreprocessResult(image=result_image, steps=steps, is_empty=False)


# ============================================================ 对外接口
def preprocess_detailed(image: ImageInput) -> PreprocessResult:
    """执行完整预处理并返回带每步预览图的 :class:`PreprocessResult`。"""
    return _run_pipeline(image, keep_steps=True)


def preprocess_image(image: ImageInput, return_steps: bool = False) -> np.ndarray | PreprocessResult:
    """把单张图片预处理为 28×28 float32 模型输入。

    参数
    ----
    image : PIL.Image.Image 或 numpy.ndarray（uint8 灰度 / RGB / RGBA，任意尺寸）
    return_steps : 默认 False，返回 ``(28, 28)`` float32、值域 [0, 1] 的数组（黑底白字）；
        为 True 时返回 :class:`PreprocessResult`（等价于 :func:`preprocess_detailed`）。
    """
    result = _run_pipeline(image, keep_steps=return_steps)
    return result if return_steps else result.image


def to_model_input(image: ImageInput) -> np.ndarray:
    """预处理并整理成可直接送入 ``model.predict`` 的批输入：形状 ``(1, 28, 28, 1)``、float32。"""
    return preprocess_image(image)[np.newaxis, :, :, np.newaxis].astype(np.float32, copy=False)


# ============================================================ TTA 多视图
def _as_28x28(image28: np.ndarray) -> np.ndarray:
    """校验并整理 TTA 输入：接受 (28, 28) 或 (28, 28, 1) 的 float 数组，裁剪到 [0, 1]。"""
    raw = np.asarray(image28)
    arr = raw.astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.shape != (CANVAS, CANVAS):
        raise ValueError(f"make_tta_views 需要形状 ({CANVAS}, {CANVAS}) 或 ({CANVAS}, {CANVAS}, 1) 的输入，实际为 {raw.shape}")
    return np.clip(arr, 0.0, 1.0)


def _shift_view(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """平移视图：把内容整体移动 (dy, dx) 像素（正值向下 / 向右），空出的边缘填 0。"""
    h, w = image.shape
    out = np.zeros_like(image)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] = image[src_y0:src_y1, src_x0:src_x1]
    return out


def _rotate_view(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """旋转视图：用 Pillow 双线性旋转 angle_deg 度（逆时针为正），超出区域填黑色 0。"""
    u8 = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    rotated = Image.fromarray(u8).rotate(
        angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0
    )
    return np.asarray(rotated, dtype=np.float32) / 255.0


def make_tta_views(image28: np.ndarray) -> list[np.ndarray]:
    """为 TTA（测试时增强）生成小幅扰动视图。

    输入 ``(28, 28)`` float32、值域 [0, 1]（也接受 ``(28, 28, 1)``），返回 7 个视图（均为 28×28 float32、[0, 1]）：
        [原图, 上移 1px, 下移 1px, 左移 1px, 右移 1px, 逆时针旋转 8°, 顺时针旋转 8°]
    第一项恒等于原图（拷贝）。推理时对每个视图分别预测再平均概率即可。
    """
    base = _as_28x28(image28)
    views = [
        base.copy(),
        _shift_view(base, -TTA_SHIFT_PX, 0),  # 上移
        _shift_view(base, TTA_SHIFT_PX, 0),  # 下移
        _shift_view(base, 0, -TTA_SHIFT_PX),  # 左移
        _shift_view(base, 0, TTA_SHIFT_PX),  # 右移
        _rotate_view(base, TTA_ROTATION_DEG),  # 逆时针 +8°
        _rotate_view(base, -TTA_ROTATION_DEG),  # 顺时针 -8°
    ]
    return [np.ascontiguousarray(v, dtype=np.float32) for v in views]
