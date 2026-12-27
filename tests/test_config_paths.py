"""config / paths 模块单元测试：常量取值、路径推导与随机种子。"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from digitrec import __version__, config, paths


def test_版本号():
    assert __version__ == "0.1.0"


def test_关键常量取值():
    assert config.SEED == 42
    assert config.IMAGE_SIZE == 28
    assert config.NUM_CLASSES == 10
    assert config.DEFAULT_BATCH_SIZE == 128
    assert config.DEFAULT_EPOCHS == 10
    assert config.VALIDATION_SPLIT == pytest.approx(0.1)
    assert config.AUGMENT_SHIFT == 2
    assert config.AUGMENT_ROTATION_DEG == pytest.approx(10.0)


def test_模型注册名与默认模型():
    assert config.MODEL_NAMES == ("mlp", "lenet5", "cnn", "minivgg", "miniresnet")
    assert config.DEFAULT_MODEL == "cnn"
    assert config.DEFAULT_MODEL in config.MODEL_NAMES


def test_路径均由项目根目录推导():
    root = Path(__file__).resolve().parents[1]
    assert paths.PROJECT_ROOT == root
    assert paths.DATA_DIR == root / "data"
    assert paths.ARTIFACTS_DIR == root / "artifacts"
    assert paths.USER_SAMPLES_DIR == root / "data" / "user_samples"
    assert paths.MNIST_CACHE == root / "data" / "mnist.npz"


def test_ensure_dir_创建多级目录且幂等(tmp_path):
    target = tmp_path / "a" / "b" / "c"
    assert not target.exists()
    assert paths.ensure_dir(target) == target
    assert target.is_dir()
    assert paths.ensure_dir(target) == target  # 已存在时不报错


def test_set_seed_可复现():
    config.set_seed(123)
    first = (random.random(), float(np.random.rand()))
    config.set_seed(123)
    second = (random.random(), float(np.random.rand()))
    assert first == second
    config.set_seed(config.SEED)  # 恢复默认种子，避免影响其它测试
