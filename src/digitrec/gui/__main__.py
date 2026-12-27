"""``python -m digitrec.gui`` 入口：启动手写数字识别桌面 GUI。"""
from __future__ import annotations

import sys

from . import run

if __name__ == "__main__":
    sys.exit(run())
