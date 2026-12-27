"""MNIST 数据管线：本地缓存定位 / 校验加载 / 分层划分验证集 / 轻量增强 / tf.data 管道。

设计要点：
- 本模块导入时不加载 TensorFlow（仅在 ``make_tf_dataset``、``augment_batch`` 内部延迟导入），
  这样只做数据划分或只跑预处理单测时无需等待 TF 初始化；
- 原版 MNIST 缓存位于 ``data/mnist.npz``（键：``x_train, y_train, x_test, y_test``），
  代码只读取、不修改缓存内容；
- 训练/验证划分严格按类别分层且由 ``seed`` 决定，同 seed 必然得到同一划分；
- 模型输入约定：``x`` 为 float32、形状 ``(N, 28, 28, 1)``、值域 ``[0, 1]``；
  ``y`` 为 int64、形状 ``(N,)``、取值 ``0..9``（不做 one-hot，配合 sparse_categorical_crossentropy）。
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import paths
from .config import (
    AUGMENT_ROTATION_DEG,
    AUGMENT_SHIFT,
    DEFAULT_BATCH_SIZE,
    IMAGE_SIZE,
    NUM_CLASSES,
    SEED,
    VALIDATION_SPLIT,
)
from .paths import MNIST_CACHE

if TYPE_CHECKING:  # 仅用于类型标注，运行时不导入 TensorFlow
    import tensorflow as tf

# MNIST 标准规模与 npz 字段名
TRAIN_SIZE = 60000
TEST_SIZE = 10000
_MNIST_KEYS = ("x_train", "y_train", "x_test", "y_test")
_SHUFFLE_BUFFER = 10000  # tf.data shuffle 的缓冲区大小


# ============================================================ 缓存定位
def ensure_mnist_cache(force: bool = False) -> Path:
    """确保本地存在 MNIST 缓存 ``data/mnist.npz``，返回其路径。

    顺序：
    1. ``data/mnist.npz`` 已存在且未指定 ``force``：直接返回（完全离线）；
    2. 否则若 Keras 默认缓存 ``~/.keras/datasets/mnist.npz`` 存在：复制到 ``data/mnist.npz``
       （离线可用，不联网）；
    3. 否则才回退调用 ``tf.keras.datasets.mnist.load_data()``（会联网下载，属兜底路径），
       保存为 npz（键：``x_train, y_train, x_test, y_test``）。

    无论哪种路径都只复制/保存原始数据，不改变缓存内容。
    """
    cache = Path(MNIST_CACHE)
    if cache.exists() and not force:
        return cache

    paths.ensure_dir(cache.parent)
    keras_cache = Path.home() / ".keras" / "datasets" / "mnist.npz"
    if keras_cache.exists() and keras_cache.resolve() != cache.resolve():
        # 先写临时文件再原子替换，避免中断时留下半个缓存
        tmp = cache.with_name(cache.name + ".tmp")
        shutil.copyfile(keras_cache, tmp)
        tmp.replace(cache)
        return cache

    # 兜底：本机既无 data/ 缓存也无 ~/.keras 缓存时才联网下载
    tf = _import_tf()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    np.savez_compressed(
        cache,
        x_train=np.asarray(x_train, dtype=np.uint8),
        y_train=np.asarray(y_train, dtype=np.uint8),
        x_test=np.asarray(x_test, dtype=np.uint8),
        y_test=np.asarray(y_test, dtype=np.uint8),
    )
    return cache


def _import_tf() -> Any:
    """延迟导入 TensorFlow（只在真正需要 tf.data / tf.Tensor 的函数里调用）。"""
    import tensorflow as tf

    return tf


# ============================================================ 原始数据加载与校验
def _check_images(name: str, x: np.ndarray) -> None:
    """校验图像数组：形状 (N, 28, 28)、像素值在 0..255、总数正确。"""
    if x.ndim != 3 or x.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"MNIST 数据校验失败：{name} 形状应为 (N, {IMAGE_SIZE}, {IMAGE_SIZE})，实际为 {x.shape}"
        )
    expected_n = TRAIN_SIZE if name == "x_train" else TEST_SIZE
    if x.shape[0] != expected_n:
        raise ValueError(f"MNIST 数据校验失败：{name} 应有 {expected_n} 条样本，实际为 {x.shape[0]} 条")
    if x.size == 0:
        raise ValueError(f"MNIST 数据校验失败：{name} 为空数组")
    if not np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype, np.complexfloating):
        raise ValueError(f"MNIST 数据校验失败：{name} 应为数值类型，实际 dtype 为 {x.dtype}")
    lo, hi = float(x.min()), float(x.max())
    if lo < 0 or hi > 255:
        raise ValueError(f"MNIST 数据校验失败：{name} 像素值应在 0..255 之间，实际为 [{lo:g}, {hi:g}]")


def _check_labels(name: str, y: np.ndarray) -> None:
    """校验标签数组：形状 (N,)、总数正确、整数且取值在 0..9。"""
    expected_n = TRAIN_SIZE if name == "y_train" else TEST_SIZE
    if y.ndim != 1:
        raise ValueError(f"MNIST 数据校验失败：{name} 形状应为 ({expected_n},)，实际为 {y.shape}")
    if y.shape[0] != expected_n:
        raise ValueError(f"MNIST 标签校验失败：{name} 应有 {expected_n} 条，实际为 {y.shape[0]} 条")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"MNIST 标签校验失败：{name} 应为整数类型，实际 dtype 为 {y.dtype}")
    lo, hi = int(y.min()), int(y.max())
    if lo < 0 or hi >= NUM_CLASSES:
        raise ValueError(f"MNIST 标签校验失败：{name} 取值应在 0..{NUM_CLASSES - 1} 之间，实际为 [{lo}, {hi}]")


def load_mnist_raw() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """从本地缓存加载并校验原始 MNIST。

    返回 ``((x_train, y_train), (x_test, y_test))``：
    - ``x_*``：uint8，形状 ``(60000, 28, 28)`` / ``(10000, 28, 28)``，像素 0..255；
    - ``y_*``：uint8，形状 ``(60000,)`` / ``(10000,)``，标签 0..9。

    任何形状 / 类型 / 取值异常都会抛出带中文说明的 ``ValueError``。
    """
    cache = ensure_mnist_cache()
    try:
        with np.load(cache, allow_pickle=False) as npz:
            missing = [k for k in _MNIST_KEYS if k not in npz.files]
            if missing:
                raise ValueError(
                    f"MNIST 缓存 {cache} 缺少字段 {missing}，请运行 `python scripts/prepare_data.py --force` 重建缓存"
                )
            arrays = {k: np.asarray(npz[k]) for k in _MNIST_KEYS}
    except ValueError:
        raise
    except Exception as exc:  # 文件损坏 / 非 npz 等情况统一转成中文 ValueError
        raise ValueError(
            f"读取 MNIST 缓存 {cache} 失败（{exc}），请运行 `python scripts/prepare_data.py --force` 重建缓存"
        ) from exc

    x_train = arrays["x_train"]
    y_train = arrays["y_train"]
    x_test = arrays["x_test"]
    y_test = arrays["y_test"]
    _check_images("x_train", x_train)
    _check_images("x_test", x_test)
    _check_labels("y_train", y_train)
    _check_labels("y_test", y_test)

    # 校验通过后统一成 uint8 返回（若缓存是其他数值 dtype，此时才安全转换）
    def _as_uint8(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.rint(arr)
        return np.ascontiguousarray(arr).astype(np.uint8)

    return (_as_uint8(x_train), _as_uint8(y_train)), (_as_uint8(x_test), _as_uint8(y_test))


# ============================================================ 分层划分
@dataclass
class Split:
    """归一化后的数据集划分（供训练 / 评估 / TTA 复用）。

    所有 ``x_*`` 为 float32、形状 ``(N, 28, 28, 1)``、值域 ``[0, 1]``；
    所有 ``y_*`` 为 int64、形状 ``(N,)``、取值 ``0..9``（不做 one-hot）。
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def _to_model_arrays(x_u8: np.ndarray, y_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把 uint8 的 (N, 28, 28) 图像与标签转成模型输入格式。"""
    x = (x_u8.astype(np.float32) / 255.0)[..., np.newaxis]  # (N, 28, 28, 1)，值域 [0, 1]
    y = y_u8.astype(np.int64)
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def load_mnist_split(seed: int = SEED, val_split: float = VALIDATION_SPLIT) -> Split:
    """加载 MNIST 并按类别分层划出验证集，返回归一化后的 :class:`Split`。

    划分规则：
    - 仅从原始训练集（60000 条）中划分；测试集（10000 条）原样保留，只用于最终评估；
    - 每个数字类别 ``c`` 取 ``round(该类样本数 × val_split)``（四舍五入，0.5 进位）条做验证；
      默认 ``val_split=0.1`` 时训练 54000 + 验证 6000（各类约 10%，保持原始类别比例，如类 1 为 674 条、
      类 5 为 542 条），测试集 10000 条不变；
    - 类内样本顺序由 ``np.random.default_rng(seed)`` 决定：同 seed 结果逐位一致，不同 seed 不同；
    - 各类挑选完成后再打乱训练集与验证集的整体顺序，避免训练批次按类别聚集。
    """
    if not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed 应为整数，实际为 {type(seed).__name__}")
    val_split = float(val_split)
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split 应在 (0, 1) 之间，实际为 {val_split}")

    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_mnist_raw()
    rng = np.random.default_rng(int(seed))

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for digit in range(NUM_CLASSES):
        class_idx = np.flatnonzero(y_train_raw == digit)  # 该类的全部样本下标（升序）
        # 每类验证样本数 = round(该类样本数 × val_split)，采用“四舍五入（0.5 进位）”：
        # 例如 6265 × 0.1 = 626.5 → 627；各类相加后默认配置恰好为 6000 条验证（每类 600）
        n_val = int(np.floor(class_idx.size * val_split + 0.5))
        shuffled = rng.permutation(class_idx)  # 固定 seed 下的类内打乱
        val_parts.append(shuffled[:n_val])
        train_parts.append(shuffled[n_val:])

    train_idx = rng.permutation(np.concatenate(train_parts))
    val_idx = rng.permutation(np.concatenate(val_parts))

    x_train, y_train = _to_model_arrays(x_train_raw[train_idx], y_train_raw[train_idx])
    x_val, y_val = _to_model_arrays(x_train_raw[val_idx], y_train_raw[val_idx])
    x_test, y_test = _to_model_arrays(x_test_raw, y_test_raw)
    return Split(x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val, x_test=x_test, y_test=y_test)


def summarize_dataset(seed: int = SEED) -> dict[str, Any]:
    """汇总默认划分的规模、类别分布与训练集像素统计（供脚本 / 报告 / 测试引用）。"""
    split = load_mnist_split(seed=seed)

    def _per_class(y: np.ndarray) -> list[int]:
        return [int(v) for v in np.bincount(y, minlength=NUM_CLASSES)]

    x_tr = split.x_train
    return {
        "train_size": int(split.y_train.shape[0]),
        "val_size": int(split.y_val.shape[0]),
        "test_size": int(split.y_test.shape[0]),
        "input_shape": [int(v) for v in x_tr.shape[1:]],
        "x_train_shape": [int(v) for v in x_tr.shape],
        "x_val_shape": [int(v) for v in split.x_val.shape],
        "x_test_shape": [int(v) for v in split.x_test.shape],
        "train_per_class": _per_class(split.y_train),
        "val_per_class": _per_class(split.y_val),
        "test_per_class": _per_class(split.y_test),
        "x_train_min": float(x_tr.min()),
        "x_train_max": float(x_tr.max()),
        "x_train_mean": float(x_tr.mean(dtype=np.float64)),
        "x_train_std": float(x_tr.std(dtype=np.float64)),
    }


# ============================================================ 轻量数据增强（纯 TensorFlow 算子）
def augment_batch(x: "tf.Tensor") -> "tf.Tensor":
    """对一个批次的图像做轻量数据增强：逐样本随机平移 ±AUGMENT_SHIFT 像素 + 随机旋转 ±AUGMENT_ROTATION_DEG 度。

    参数
    ----
    x : tf.Tensor / 可转张量的数组
        形状 ``(B, H, W, 1)``、float32、值域 ``[0, 1]`` 的批次（H = W = 28）。

    返回
    ----
    tf.Tensor
        形状 ``(B, H, W, 1)``、float32、值域 ``[0, 1]``；旋转/平移后越界的区域填充 0（黑色背景）。

    实现说明
    --------
    - 每个样本独立采样平移量 ``(dx, dy) ∈ [-2, 2]``（整数像素）与旋转角 ``θ ∈ [-10°, 10°]``；
    - 用“输出像素 → 原图像素”的仿射逆映射 + 双线性采样实现（纯 ``tf.*`` 算子，不依赖 scipy /
      OpenCV / Keras 图像层，CPU/GPU 均可运行，也支持 ``tf.data.Dataset.map`` 里的动态 batch 维）；
    - 双线性权重与越界掩码保证输出仍为 [0, 1] 的凸组合，不会产生过冲。
    """
    tf = _import_tf()
    x = tf.convert_to_tensor(x)
    if x.shape.rank != 4:
        raise ValueError(f"augment_batch 需要形状 (B, H, W, 1) 的批次张量，实际秩为 {x.shape.rank}")
    x = tf.cast(x, tf.float32)

    shape = tf.shape(x)
    batch, height, width = shape[0], shape[1], shape[2]

    # ---- 1) 逐样本采样随机参数：整数平移（±AUGMENT_SHIFT 像素）与旋转角（±AUGMENT_ROTATION_DEG 度）
    n_shift = 2 * AUGMENT_SHIFT + 1
    dy = tf.random.uniform([batch], minval=0, maxval=n_shift, dtype=tf.int32) - AUGMENT_SHIFT
    dx = tf.random.uniform([batch], minval=0, maxval=n_shift, dtype=tf.int32) - AUGMENT_SHIFT
    dy = tf.clip_by_value(dy, -AUGMENT_SHIFT, AUGMENT_SHIFT)
    dx = tf.clip_by_value(dx, -AUGMENT_SHIFT, AUGMENT_SHIFT)
    angle_deg = tf.random.uniform(
        [batch], minval=-AUGMENT_ROTATION_DEG, maxval=AUGMENT_ROTATION_DEG, dtype=tf.float32
    )
    angle = angle_deg * (np.pi / 180.0)

    # ---- 2) 输出像素坐标网格（行 y、列 x）及其相对图像中心 (cx, cy) 的偏移
    yy, xx = tf.meshgrid(
        tf.range(height, dtype=tf.float32), tf.range(width, dtype=tf.float32), indexing="ij"
    )
    cx = tf.cast(width - 1, tf.float32) / 2.0
    cy = tf.cast(height - 1, tf.float32) / 2.0
    # 先去掉平移量：输出像素 (x, y) 对应“已平移图像”中的 (x - dx, y - dy)
    ox = xx[None, :, :] - cx - tf.cast(dx, tf.float32)[:, None, None]
    oy = yy[None, :, :] - cy - tf.cast(dy, tf.float32)[:, None, None]

    # ---- 3) 反向旋转：源坐标 = R(-θ) · 目标偏移 + 中心
    cos_a = tf.cos(angle)[:, None, None]
    sin_a = tf.sin(angle)[:, None, None]
    src_x = cos_a * ox + sin_a * oy + cx
    src_y = -sin_a * ox + cos_a * oy + cy

    # ---- 4) 双线性采样（越界邻居按 0 处理 → 黑色填充）
    x0 = tf.floor(src_x)
    y0 = tf.floor(src_y)
    wx = src_x - x0
    wy = src_y - y0
    x0i = tf.cast(x0, tf.int32)
    y0i = tf.cast(y0, tf.int32)

    gray = x[..., 0]  # (B, H, W)
    batch_idx = tf.broadcast_to(tf.reshape(tf.range(batch), [-1, 1, 1]), tf.shape(x0i))

    def _sample(yi: "tf.Tensor", xi: "tf.Tensor") -> "tf.Tensor":
        valid = (yi >= 0) & (yi < height) & (xi >= 0) & (xi < width)
        yi_c = tf.clip_by_value(yi, 0, height - 1)
        xi_c = tf.clip_by_value(xi, 0, width - 1)
        idx = tf.stack([batch_idx, yi_c, xi_c], axis=-1)
        vals = tf.gather_nd(gray, idx)
        return tf.where(valid, vals, tf.zeros_like(vals))

    top_left = _sample(y0i, x0i)
    top_right = _sample(y0i, x0i + 1)
    bottom_left = _sample(y0i + 1, x0i)
    bottom_right = _sample(y0i + 1, x0i + 1)
    out = (
        top_left * (1.0 - wx) * (1.0 - wy)
        + top_right * wx * (1.0 - wy)
        + bottom_left * (1.0 - wx) * wy
        + bottom_right * wx * wy
    )
    out = tf.clip_by_value(out, 0.0, 1.0)
    return tf.expand_dims(out, axis=-1)


def _augment_map(xb: "tf.Tensor", yb: "tf.Tensor") -> tuple["tf.Tensor", "tf.Tensor"]:
    """供 ``tf.data.Dataset.map`` 使用的函数：只增强图像，标签保持不变。"""
    return augment_batch(xb), yb


# ============================================================ tf.data 管道
def _check_model_arrays(x: np.ndarray, y: np.ndarray) -> None:
    """校验模型输入数组：x 为 (N, 28, 28, 1)，y 为 (N,)，长度一致。"""
    if x.ndim != 4 or x.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 1):
        raise ValueError(f"make_tf_dataset 需要形状 (N, {IMAGE_SIZE}, {IMAGE_SIZE}, 1) 的图像，实际为 {x.shape}")
    if y.ndim != 1:
        raise ValueError(f"make_tf_dataset 需要形状 (N,) 的标签，实际为 {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"make_tf_dataset 的图像与标签数量不一致：{x.shape[0]} != {y.shape[0]}")


def make_tf_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = False,
    seed: int = SEED,
    augment: bool = False,
) -> "tf.data.Dataset":
    """把 ``(x, y)`` 数组包装成 ``tf.data.Dataset``，每个元素为 ``(xb, yb)``。

    参数
    ----
    x : np.ndarray，float32，形状 ``(N, 28, 28, 1)``、值域 [0, 1]
    y : np.ndarray，整型，形状 ``(N,)``（转为 int64）
    batch_size : 批大小（默认 128）；``drop_remainder=False``，最后一批可小于 batch_size
    shuffle : 是否打乱（缓冲区 10000，使用 ``seed`` 保证同 seed 首个 epoch 顺序可复现）
    seed : 打乱与增强的随机种子
    augment : 是否对每个训练批做轻量增强（见 :func:`augment_batch`），通常在训练集上开启

    返回
    ----
    tf.data.Dataset，元素 ``(xb, yb)``：``xb`` 为 float32 ``(B, 28, 28, 1)``，``yb`` 为 int64 ``(B,)``；
    已设置 ``prefetch(tf.data.AUTOTUNE)``。
    """
    if not isinstance(batch_size, (int, np.integer)) or int(batch_size) <= 0:
        raise ValueError(f"batch_size 应为正整数，实际为 {batch_size}")
    batch_size = int(batch_size)

    x = np.ascontiguousarray(x, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.int64)
    _check_model_arrays(x, y)

    tf = _import_tf()
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        buffer_size = min(int(y.shape[0]), _SHUFFLE_BUFFER) if y.shape[0] > 0 else 1
        ds = ds.shuffle(buffer_size=buffer_size, seed=int(seed), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)
    if augment:
        ds = ds.map(_augment_map)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
