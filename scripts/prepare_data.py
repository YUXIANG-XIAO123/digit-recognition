"""数据准备与校验脚本：定位 / 构建 MNIST 本地缓存，打印数据集统计并校验分层划分。

用法：
    python scripts/prepare_data.py            # 使用已有缓存（无缓存时先从 ~/.keras 复制）
    python scripts/prepare_data.py --force    # 强制从 ~/.keras/datasets/mnist.npz 重新复制缓存
    python scripts/prepare_data.py --seed 42  # 指定分层划分随机种子（默认 42）

正常结束退出码 0；任何校验失败输出中文错误并以非零退出码结束。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# 允许直接 `python scripts/prepare_data.py` 运行：把 src 加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from digitrec import config, paths  # noqa: E402
from digitrec.data import ensure_mnist_cache, load_mnist_raw, load_mnist_split  # noqa: E402


def _fmt_counts(counts) -> str:
    """把每类样本数格式化成 ``0:5400 1:5400 ...`` 的形式。"""
    return " ".join(f"{digit}:{int(n)}" for digit, n in enumerate(counts))


def _per_class(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=config.NUM_CLASSES)


def _print_split_stats(name: str, x: np.ndarray, y: np.ndarray) -> None:
    print(f"  {name:<5} x={tuple(x.shape)} dtype={x.dtype}  y={tuple(y.shape)} dtype={y.dtype}  "
          f"像素范围=[{x.min():.4f}, {x.max():.4f}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="准备并校验 MNIST 本地缓存（离线可用，不修改数据内容）")
    parser.add_argument("--force", action="store_true", help="忽略已有 data/mnist.npz，重新从本地缓存复制/构建")
    parser.add_argument("--seed", type=int, default=config.SEED, help=f"分层划分随机种子（默认 {config.SEED}）")
    args = parser.parse_args(argv)

    try:
        # ---- 1) 缓存定位 / 构建
        cache_path = ensure_mnist_cache(force=args.force)
        if not cache_path.exists():
            raise FileNotFoundError(f"未能生成 MNIST 缓存：{cache_path}")
        size_mb = cache_path.stat().st_size / (1024 * 1024)
        print("=" * 72)
        print("MNIST 数据准备与校验")
        print("=" * 72)
        print(f"[缓存] 路径：{cache_path}  （{size_mb:.2f} MB，强制重建={'是' if args.force else '否'}）")

        # ---- 2) 原始数据加载与校验（形状 / dtype / 标签范围）
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_mnist_raw()
        print(f"[原始] 训练集条数：{len(x_train_raw)}  测试集条数：{len(x_test_raw)}")
        print(f"       x_train={tuple(x_train_raw.shape)} {x_train_raw.dtype}  "
              f"y_train={tuple(y_train_raw.shape)} {y_train_raw.dtype}")
        print(f"       x_test ={tuple(x_test_raw.shape)} {x_test_raw.dtype}  "
              f"y_test ={tuple(y_test_raw.shape)} {y_test_raw.dtype}")
        print(f"       像素值范围：[{int(x_train_raw.min())}, {int(x_train_raw.max())}]（uint8，0=黑 255=白）")
        print(f"       标签范围：[{int(y_train_raw.min())}, {int(y_train_raw.max())}]")
        print(f"       原始训练集每类样本数：{_fmt_counts(_per_class(y_train_raw))}")
        print(f"       原始测试集每类样本数：{_fmt_counts(_per_class(y_test_raw))}")

        # ---- 3) 分层划分验证集（只从训练集划，测试集保持原样）
        split = load_mnist_split(seed=args.seed)
        print(f"[划分] seed={args.seed}，按类别分层验证集比例={config.VALIDATION_SPLIT}（仅从训练集划分，测试集不动）")
        print(f"       划分后条数：train={len(split.x_train)}  val={len(split.x_val)}  test={len(split.x_test)}")
        _print_split_stats("train", split.x_train, split.y_train)
        _print_split_stats("val", split.x_val, split.y_val)
        _print_split_stats("test", split.x_test, split.y_test)
        print(f"       训练集每类样本数：{_fmt_counts(_per_class(split.y_train))}")
        print(f"       验证集每类条数  ：{_fmt_counts(_per_class(split.y_val))}")
        print(f"       测试集每类样本数：{_fmt_counts(_per_class(split.y_test))}")

        # ---- 4) 像素统计（float32 [0,1]，供后续标准化/参考）
        x_tr = split.x_train
        mean = float(x_tr.mean(dtype=np.float64))
        std = float(x_tr.std(dtype=np.float64))
        print(f"[统计] 训练集像素均值={mean:.6f}  标准差={std:.6f}  （已归一化到 [0,1]，未做逐通道减均值）")
        print(f"       验证集像素均值={float(split.x_val.mean(dtype=np.float64)):.6f}  "
              f"测试集像素均值={float(split.x_test.mean(dtype=np.float64)):.6f}")

        # ---- 5) 断言关键不变量（失败会抛出 AssertionError 被下方捕获）
        # 分层口径：每类验证条数 = round(该类训练样本数 × val_split)（0.5 进位，与 data.load_mnist_split 一致）
        expected_val_per_class = np.floor(_per_class(y_train_raw) * config.VALIDATION_SPLIT + 0.5).astype(int)
        assert len(split.y_train) == 54000, f"训练集条数异常：{len(split.y_train)}"
        assert len(split.y_val) == 6000, f"验证集条数异常：{len(split.y_val)}"
        assert len(split.y_test) == 10000, f"测试集条数异常：{len(split.y_test)}"
        assert np.array_equal(_per_class(split.y_val), expected_val_per_class), (
            f"验证集未按类别分层：实际 {_per_class(split.y_val).tolist()}，期望 {expected_val_per_class.tolist()}"
        )
        assert np.array_equal(_per_class(split.y_train) + _per_class(split.y_val), _per_class(y_train_raw)), (
            "训练/验证的类别计数之和与原始训练集不一致"
        )
        assert np.array_equal(split.y_test, y_test_raw.astype(np.int64)), "测试集标签顺序被改动"
        assert float(split.x_train.min()) >= 0.0 and float(split.x_train.max()) <= 1.0, "训练集未归一化到 [0,1]"

        print("[结果] 校验通过：缓存、形状、标签范围、分层划分全部正常。")
        print("=" * 72)
        return 0
    except Exception as exc:  # 统一转中文错误 + 非零退出码
        print(f"[错误] 数据准备/校验失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
