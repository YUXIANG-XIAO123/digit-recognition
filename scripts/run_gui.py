"""启动手写数字识别桌面 GUI（薄封装）。

用法：
    python scripts/run_gui.py          # 等价于 python -m digitrec.gui
    python -m digitrec.gui             # 需已把 src 加入 PYTHONPATH 或安装包

脚本会自动把 ``src`` 加入 ``sys.path``，因此无需安装包或设置 PYTHONPATH。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 允许直接 `python scripts/run_gui.py` 运行：把 src 加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from digitrec.gui import run  # noqa: E402


if __name__ == "__main__":
    sys.exit(run())
