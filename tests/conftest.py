"""pytest 公共配置：把 ``src`` 加入 ``sys.path``，使测试无需安装包即可 ``from digitrec import ...``。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# 降低 TensorFlow 的 INFO 日志噪音（只影响日志级别，不影响计算）
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
