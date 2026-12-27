"""数据管线单元测试：缓存定位、原始数据校验、分层划分、tf.data 管道与轻量增强。

全部测试离线运行（直接使用本地 ``data/mnist.npz`` 缓存），不联网。
"""
from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from digitrec import config, data, paths

TRAIN_SIZE = 60000
VAL_SIZE = 6000
TEST_SIZE = 10000


# ============================================================ 测试夹具（模块级，避免重复加载大数组）
@pytest.fixture(scope="module")
def raw():
    """原始 uint8 MNIST：((x_train, y_train), (x_test, y_test))。"""
    return data.load_mnist_raw()


@pytest.fixture(scope="module")
def split():
    """默认 seed 的归一化分层划分结果。"""
    return data.load_mnist_split(seed=config.SEED)


def _per_class(y: np.ndarray) -> np.ndarray:
    """统计 0..9 每类样本数。"""
    return np.bincount(np.asarray(y), minlength=config.NUM_CLASSES)


def _to_uint8(x: np.ndarray) -> np.ndarray:
    """把 (N, 28, 28, 1) float32 [0,1] 还原为 (N, 28, 28) uint8。"""
    return np.rint(x[..., 0] * 255.0).astype(np.uint8)


def _collect(ds) -> tuple[np.ndarray, np.ndarray]:
    """把一个 tf.data.Dataset 的全部批次拼成 (x, y) numpy 数组。"""
    xs, ys = [], []
    for xb, yb in ds:
        xs.append(xb.numpy())
        ys.append(yb.numpy())
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


# ============================================================ 缓存与原始数据
def test_缓存文件存在且_ensure_mnist_cache_不重复拷贝():
    assert paths.MNIST_CACHE.is_file(), f"缺少 MNIST 本地缓存：{paths.MNIST_CACHE}"
    size_before = paths.MNIST_CACHE.stat().st_size
    mtime_before = paths.MNIST_CACHE.stat().st_mtime_ns
    # 已存在且未指定 force：直接返回原路径，不重写文件
    assert data.ensure_mnist_cache() == paths.MNIST_CACHE
    assert data.ensure_mnist_cache(force=False) == paths.MNIST_CACHE
    assert paths.MNIST_CACHE.stat().st_size == size_before
    assert paths.MNIST_CACHE.stat().st_mtime_ns == mtime_before


def test_原始数据形状_dtype_与取值范围(raw):
    (x_train, y_train), (x_test, y_test) = raw
    assert x_train.shape == (TRAIN_SIZE, 28, 28) and x_train.dtype == np.uint8
    assert x_test.shape == (TEST_SIZE, 28, 28) and x_test.dtype == np.uint8
    assert y_train.shape == (TRAIN_SIZE,) and y_train.dtype == np.uint8
    assert y_test.shape == (TEST_SIZE,) and y_test.dtype == np.uint8
    # 像素值在 uint8 范围且确实用到了全范围
    assert int(x_train.min()) == 0 and int(x_train.max()) == 255
    # 标签只取 0..9，且每个数字都出现
    assert int(y_train.min()) == 0 and int(y_train.max()) == 9
    assert int(y_test.min()) == 0 and int(y_test.max()) == 9
    assert np.all(_per_class(y_train) > 0) and np.all(_per_class(y_test) > 0)
    assert int(_per_class(y_train).sum()) == TRAIN_SIZE
    assert int(_per_class(y_test).sum()) == TEST_SIZE


def test_缓存字段缺失时抛出中文错误(tmp_path, monkeypatch):
    bad = tmp_path / "missing_keys.npz"
    np.savez(bad, x_train=np.zeros((TRAIN_SIZE, 28, 28), np.uint8))
    monkeypatch.setattr(data, "MNIST_CACHE", bad)
    with pytest.raises(ValueError, match="缺少字段"):
        data.load_mnist_raw()


def test_缓存形状异常时抛出中文错误(tmp_path, monkeypatch):
    bad = tmp_path / "bad_shape.npz"
    np.savez(
        bad,
        x_train=np.zeros((100, 28, 28), np.uint8),
        y_train=np.zeros(100, np.uint8),
        x_test=np.zeros((TEST_SIZE, 28, 28), np.uint8),
        y_test=np.zeros(TEST_SIZE, np.uint8),
    )
    monkeypatch.setattr(data, "MNIST_CACHE", bad)
    with pytest.raises(ValueError, match="x_train 形状|应有 60000 条"):
        data.load_mnist_raw()


def test_缓存标签越界时抛出中文错误(tmp_path, monkeypatch):
    bad = tmp_path / "bad_label.npz"
    y_train = np.zeros(TRAIN_SIZE, np.uint8)
    y_train[0] = 10  # 非法标签
    np.savez(
        bad,
        x_train=np.zeros((TRAIN_SIZE, 28, 28), np.uint8),
        y_train=y_train,
        x_test=np.zeros((TEST_SIZE, 28, 28), np.uint8),
        y_test=np.zeros(TEST_SIZE, np.uint8),
    )
    monkeypatch.setattr(data, "MNIST_CACHE", bad)
    with pytest.raises(ValueError, match="取值应在 0..9"):
        data.load_mnist_raw()


# ============================================================ 分层划分
def test_分层划分的规模与类别分布(split, raw):
    (_, y_train_raw), (_, y_test_raw) = raw
    assert split.x_train.shape == (TRAIN_SIZE - VAL_SIZE, 28, 28, 1)
    assert split.x_val.shape == (VAL_SIZE, 28, 28, 1)
    assert split.x_test.shape == (TEST_SIZE, 28, 28, 1)
    assert split.x_train.dtype == split.x_val.dtype == split.x_test.dtype == np.float32
    assert split.y_train.dtype == split.y_val.dtype == split.y_test.dtype == np.int64
    assert split.y_train.shape == (TRAIN_SIZE - VAL_SIZE,)
    assert split.y_val.shape == (VAL_SIZE,)
    assert split.y_test.shape == (TEST_SIZE,)

    # 每类验证条数 = round(该类样本数 × 0.1)（0.5 进位）；各类相加恰为 6000
    expected_val = np.floor(_per_class(y_train_raw) * config.VALIDATION_SPLIT + 0.5).astype(int)
    assert np.array_equal(_per_class(split.y_val), expected_val)
    assert int(_per_class(split.y_val).sum()) == VAL_SIZE
    # 训练 + 验证 的类别计数严格还原原始训练集；测试集保持原分布
    assert np.array_equal(_per_class(split.y_train) + _per_class(split.y_val), _per_class(y_train_raw))
    assert np.array_equal(_per_class(split.y_test), _per_class(y_test_raw))

    # 值与类型范围
    for x in (split.x_train, split.x_val, split.x_test):
        assert np.isfinite(x).all()
        assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
        assert float(x.max()) > 0.99  # 仍保留纯白笔画像素 (1.0)
    for y in (split.y_train, split.y_val, split.y_test):
        assert int(y.min()) == 0 and int(y.max()) == 9


def test_划分样本与原始数据逐张对应且互不重叠(split, raw):
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = raw
    # 原始训练集每张图的字节 → 标签 映射（MNIST 训练集图片互不相同）
    label_of = {img.tobytes(): int(lbl) for img, lbl in zip(x_train_raw, y_train_raw)}
    assert len(label_of) == TRAIN_SIZE

    keys_per_split = {}
    for name, (x, y) in {"train": (split.x_train, split.y_train), "val": (split.x_val, split.y_val)}.items():
        u8 = _to_uint8(x)
        keys = [img.tobytes() for img in u8]
        assert len(set(keys)) == len(keys), f"{name} 中存在重复图片"
        assert all(k in label_of for k in keys), f"{name} 中存在不属于原始训练集的图片"
        assert np.array_equal(np.array([label_of[k] for k in keys]), y), f"{name} 标签与原图不对应"
        keys_per_split[name] = set(keys)

    # 训练集与验证集互不重叠，并集恰为原始 60000 张（证明是严格划分而非拷贝）
    assert not (keys_per_split["train"] & keys_per_split["val"]), "训练集与验证集出现重叠样本"
    assert len(keys_per_split["train"] | keys_per_split["val"]) == TRAIN_SIZE

    # 测试集原样保留：顺序、像素、标签都不变
    assert np.array_equal(_to_uint8(split.x_test), x_test_raw)
    assert np.array_equal(split.y_test, y_test_raw.astype(np.int64))


def test_同种子划分结果逐位一致(split):
    again = data.load_mnist_split(seed=config.SEED)
    assert np.array_equal(again.y_train, split.y_train)
    assert np.array_equal(again.y_val, split.y_val)
    assert np.array_equal(again.x_val, split.x_val)
    assert np.array_equal(again.x_train, split.x_train)
    assert np.array_equal(again.x_test, split.x_test)


def test_不同种子划分结果不同但分层数量不变(split):
    other = data.load_mnist_split(seed=config.SEED + 1)
    assert not np.array_equal(other.y_val, split.y_val), "换种子后验证集标签顺序不应完全相同"
    assert not np.array_equal(other.x_val, split.x_val), "换种子后验证集样本不应完全相同"
    assert not np.array_equal(other.y_train, split.y_train)
    # 分层口径与样本总数与种子无关
    assert np.array_equal(_per_class(other.y_val), _per_class(split.y_val))
    assert np.array_equal(_per_class(other.y_train), _per_class(split.y_train))


def test_非法划分参数抛出中文_ValueError():
    with pytest.raises(ValueError, match="val_split"):
        data.load_mnist_split(val_split=0.0)
    with pytest.raises(ValueError, match="val_split"):
        data.load_mnist_split(val_split=1.5)
    with pytest.raises(ValueError, match="seed"):
        data.load_mnist_split(seed="42")  # type: ignore[arg-type]


def test_summarize_dataset_统计口径(split, raw):
    stats = data.summarize_dataset(seed=config.SEED)
    assert stats["train_size"] == TRAIN_SIZE - VAL_SIZE
    assert stats["val_size"] == VAL_SIZE
    assert stats["test_size"] == TEST_SIZE
    assert stats["input_shape"] == [28, 28, 1]
    assert stats["train_per_class"] == _per_class(split.y_train).tolist()
    assert stats["val_per_class"] == _per_class(split.y_val).tolist()
    assert stats["test_per_class"] == _per_class(split.y_test).tolist()
    # 归一化到 [0,1] 后训练集像素均值约 0.13、标准差约 0.31（MNIST 稀疏笔画 + 大片黑底）
    assert 0.12 < stats["x_train_mean"] < 0.14
    assert 0.29 < stats["x_train_std"] < 0.33
    assert stats["x_train_min"] == 0.0 and stats["x_train_max"] == 1.0


# ============================================================ tf.data 管道
def test_tf数据集元素规格与批次数(split):
    x_small, y_small = split.x_train[:1000], split.y_train[:1000]
    ds = data.make_tf_dataset(x_small, y_small, batch_size=128)
    assert isinstance(ds, tf.data.Dataset)

    xb, yb = next(iter(ds))
    assert xb.shape == (128, 28, 28, 1) and xb.dtype == tf.float32
    assert yb.shape == (128,) and yb.dtype == tf.int64

    # 1000 = 7 × 128 + 104，drop_remainder=False 时最后一批 104 条
    sizes = [int(xb.shape[0]) for xb, _ in ds]
    assert sizes == [128] * 7 + [104]
    assert sum(sizes) == 1000

    # 不 shuffle、不增强时顺序与内容必须与输入完全一致
    xs, ys = _collect(ds)
    assert xs.shape == (1000, 28, 28, 1) and xs.dtype == np.float32
    assert np.array_equal(xs, x_small)
    assert np.array_equal(ys, y_small)


def test_tf数据集自动分批覆盖全部训练集(split):
    # 只验证批次数与样本数，不保存全部数组；54000 / 128 → 422 批（421×128 + 112）
    ds = data.make_tf_dataset(split.x_train, split.y_train, batch_size=128)
    n_batches, n_samples, last_size = 0, 0, 0
    for xb, _ in ds:
        n_batches += 1
        last_size = int(xb.shape[0])
        n_samples += last_size
    assert n_batches == 422
    assert n_samples == TRAIN_SIZE - VAL_SIZE == 54000
    assert last_size == 54000 - 421 * 128 == 112


def test_shuffle不改变样本集合且同种子顺序可复现(split):
    n = 4096
    x_small, y_small = split.x_train[:n], split.y_train[:n]
    ds = data.make_tf_dataset(x_small, y_small, batch_size=256, shuffle=True, seed=123)
    xs, ys = _collect(ds)

    # 样本总数、形状、类别分布、像素总和均不变（只是顺序变了）
    assert xs.shape == (n, 28, 28, 1) and ys.shape == (n,)
    assert np.array_equal(_per_class(ys), _per_class(y_small))
    assert np.isclose(xs.sum(dtype=np.float64), x_small.sum(dtype=np.float64), rtol=1e-5)
    assert not np.array_equal(ys[:256], y_small[:256]), "开启 shuffle 后首批顺序应与原顺序不同"

    # 同 seed 重新构建：首个 epoch 的批次顺序可复现
    ds_same = data.make_tf_dataset(x_small, y_small, batch_size=256, shuffle=True, seed=123)
    xb_same, yb_same = next(iter(ds_same))
    assert np.array_equal(yb_same.numpy(), ys[:256])
    assert np.array_equal(xb_same.numpy(), xs[:256])

    # 不同 seed：首批顺序不同
    ds_other = data.make_tf_dataset(x_small, y_small, batch_size=256, shuffle=True, seed=124)
    _, yb_other = next(iter(ds_other))
    assert not np.array_equal(yb_other.numpy(), ys[:256])


def test_增强数据集形状值域与标签保持不变(split):
    n = 512
    x_small, y_small = split.x_train[:n], split.y_train[:n]
    ds = data.make_tf_dataset(x_small, y_small, batch_size=64, augment=True, seed=config.SEED)
    xs, ys = _collect(ds)

    assert xs.shape == (n, 28, 28, 1) and xs.dtype == np.float32
    assert ys.dtype == np.int64 and np.array_equal(ys, y_small), "增强不应改变标签与样本顺序"
    assert float(xs.min()) >= 0.0 and float(xs.max()) <= 1.0
    assert float(xs.max()) > 0.99, "增强后仍应有接近 1 的亮笔画"

    # 与原始输入不完全相同（确实做了平移/旋转）
    assert not np.array_equal(xs, x_small)
    mean_abs_diff = float(np.mean(np.abs(xs - x_small)))
    assert 0.01 < mean_abs_diff < 0.5, f"增强幅度异常：{mean_abs_diff}"

    # 墨迹总量只应因边缘裁切略有减少（不应大面积丢失或异常放大）
    ink_ratio = float(xs.sum(dtype=np.float64) / x_small.sum(dtype=np.float64))
    assert 0.75 < ink_ratio < 1.10, f"增强后墨迹总量比例异常：{ink_ratio}"


def test_augment_batch_形状值域与随机性(split):
    x = tf.constant(split.x_train[:32])
    tf.random.set_seed(7)
    out = data.augment_batch(x)
    assert out.shape == (32, 28, 28, 1) and out.dtype == tf.float32
    o = out.numpy()
    assert float(o.min()) >= 0.0 and float(o.max()) <= 1.0
    assert not np.array_equal(o, x.numpy()), "增强输出应与输入不同"
    assert float(np.mean(np.abs(o - x.numpy()))) > 0.01

    # 同一随机状态 → 逐位可复现；连续两次调用 → 结果不同（随机性生效）
    tf.random.set_seed(7)
    again = data.augment_batch(x).numpy()
    assert np.array_equal(o, again), "相同随机种子下 augment_batch 应可复现"
    another = data.augment_batch(x).numpy()
    assert not np.array_equal(o, another), "连续两次增强结果应不同"

    # 全 1 输入：输出仍在 [0,1]，且大部分区域保留（平移/旋转只裁掉边缘）
    ones = data.augment_batch(tf.ones((64, 28, 28, 1)))
    assert float(tf.reduce_min(ones)) >= 0.0 and float(tf.reduce_max(ones)) <= 1.0
    assert 0.75 < float(tf.reduce_mean(ones)) < 1.0
    # 全 0 输入：保持全 0（黑色背景填 0）
    assert float(tf.reduce_sum(data.augment_batch(tf.zeros((4, 28, 28, 1))))) == 0.0

    # 支持 tf.function 内的动态 batch 维（dataset.map 的最后一批就是动态维度）
    @tf.function
    def _aug(z):
        return data.augment_batch(z)

    assert tuple(_aug(tf.constant(split.x_train[:5])).shape) == (5, 28, 28, 1)


def test_augment_batch_非法输入报错():
    with pytest.raises(ValueError, match="秩"):
        data.augment_batch(tf.zeros((28, 28, 1)))


def test_make_tf_dataset_非法输入报错(split):
    with pytest.raises(ValueError, match="形状"):
        data.make_tf_dataset(split.x_train[:8, :, :, 0], split.y_train[:8])  # 缺少通道维
    with pytest.raises(ValueError, match="形状"):
        data.make_tf_dataset(np.zeros((8, 28, 28, 2), np.float32), split.y_train[:8])
    with pytest.raises(ValueError, match="数量不一致"):
        data.make_tf_dataset(split.x_train[:8], split.y_train[:7])
    with pytest.raises(ValueError, match="batch_size"):
        data.make_tf_dataset(split.x_train[:8], split.y_train[:8], batch_size=0)
