"""项目路径解析：所有路径均由本文件位置推导，不硬编码绝对路径、不依赖当前工作目录。"""
from __future__ import annotations

from pathlib import Path

# src/digitrec/paths.py -> parents[2] 即项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"  # 数据目录（不入库）
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # 训练产物目录（权重/历史/指标/图表）
USER_SAMPLES_DIR = DATA_DIR / "user_samples"  # GUI 采集的自建样本：<label>/<timestamp>.png
MNIST_CACHE = DATA_DIR / "mnist.npz"  # MNIST 本地缓存（键：x_train / y_train / x_test / y_test）


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在（支持多级创建），返回对应的 Path 对象。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
