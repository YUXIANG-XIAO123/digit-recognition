"""项目路径解析：所有路径均由本文件位置（或打包后 exe 位置）推导，不硬编码绝对路径、不依赖当前工作目录。"""
from __future__ import annotations

import sys
from pathlib import Path


def _project_root() -> Path:
    """返回项目根目录。

    - 源码运行：``src/digitrec/paths.py`` 向上两级即仓库根目录；
    - PyInstaller 打包运行（``sys.frozen``）：以可执行文件所在目录为根，
      因此把 ``artifacts/`` 放在 exe 同级目录即可被正常发现，数据与样本也写在这里。
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = _project_root()

DATA_DIR = PROJECT_ROOT / "data"  # 数据目录（不入库）
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # 训练产物目录（权重/历史/指标/图表）
USER_SAMPLES_DIR = DATA_DIR / "user_samples"  # GUI 采集的自建样本：<label>/<timestamp>.png
MNIST_CACHE = DATA_DIR / "mnist.npz"  # MNIST 本地缓存（键：x_train / y_train / x_test / y_test）


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在（支持多级创建），返回对应的 Path 对象。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
