"""训练流水线冒烟测试：用 MLP 在完整 MNIST 上跑 1 个 epoch，验证真实链路与全部产物。

说明：为不覆盖正式的 ``artifacts/mlp``（后续可能用更多 epoch 训练），测试期间把
``digitrec.train.ARTIFACTS_DIR`` 临时替换为 pytest 临时目录；产物相对路径仍应为
``artifacts/mlp/model.keras``。训练使用完整 54000 训练 / 6000 验证 / 10000 测试，不截断数据。
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest
from tensorflow import keras

from digitrec import config, data
from digitrec import train as train_module

LOG_HEADER = "epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_s"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """在临时 artifacts 目录里跑 1 个 epoch 的 MLP（batch 64、关闭增强），返回 (artifacts 目录, metrics)。"""
    artifacts_dir = tmp_path_factory.mktemp("artifacts")
    original = train_module.ARTIFACTS_DIR
    train_module.ARTIFACTS_DIR = artifacts_dir
    try:
        metrics = train_module.train_model("mlp", epochs=1, batch_size=64, augment=False)
    finally:
        train_module.ARTIFACTS_DIR = original  # 恢复真实产物目录，避免影响其它测试
    return artifacts_dir, metrics


# ============================================================ 产物文件
def test_训练产物四个文件全部生成(trained):
    artifacts_dir, metrics = trained
    out_dir = artifacts_dir / "mlp"
    for filename in ("model.keras", "history.json", "metrics.json", "train_log.txt"):
        path = out_dir / filename
        assert path.is_file(), f"缺少训练产物：{filename}"
        assert path.stat().st_size > 0, f"训练产物为空：{filename}"
    assert metrics["saved_model_path"] == "artifacts/mlp/model.keras"


# ============================================================ metrics.json
def test_metrics_字段完整且取值合理(trained):
    artifacts_dir, metrics = trained
    on_disk = json.loads((artifacts_dir / "mlp" / "metrics.json").read_text(encoding="utf-8"))
    assert on_disk == metrics, "返回的 metrics 应与落盘的 metrics.json 一致"

    required = {
        "model",
        "display_name",
        "seed",
        "epochs_requested",
        "epochs_run",
        "batch_size",
        "lr",
        "augment",
        "patience",
        "params_total",
        "params_trainable",
        "test_accuracy",
        "test_loss",
        "best_val_accuracy",
        "train_time_s",
        "avg_epoch_time_s",
        "saved_model_path",
        "tensorflow_version",
        "keras_version",
        "finished_at",
    }
    assert required <= set(metrics), f"metrics 缺少字段：{required - set(metrics)}"

    assert metrics["model"] == "mlp"
    assert "MLP" in metrics["display_name"]
    assert metrics["seed"] == config.SEED
    assert metrics["epochs_requested"] == 1
    assert metrics["epochs_run"] == 1
    assert metrics["batch_size"] == 64
    assert metrics["lr"] == pytest.approx(1e-3)
    assert metrics["augment"] is False
    assert metrics["patience"] == 3
    # MLP 参数量固定：535,818（可训练 + 不可训练 = 总数）
    assert metrics["params_total"] == 535_818
    assert metrics["params_trainable"] + metrics["params_non_trainable"] == metrics["params_total"]
    # 1 个 epoch 的 MLP 测试准确率应明显高于随机猜测（0.1），实测通常 > 0.90
    assert 0.8 <= metrics["test_accuracy"] <= 1.0
    assert metrics["test_loss"] > 0.0
    assert 0.8 <= metrics["best_val_accuracy"] <= 1.0
    assert metrics["train_time_s"] > 0.0
    assert metrics["avg_epoch_time_s"] > 0.0
    assert metrics["avg_epoch_time_s"] == pytest.approx(metrics["train_time_s"], abs=0.01)
    assert metrics["tensorflow_version"] and metrics["keras_version"]
    datetime.fromisoformat(metrics["finished_at"])  # 本地时间 ISO 字符串可解析


def test_metrics_不含本机绝对路径(trained):
    artifacts_dir, metrics = trained
    raw = (artifacts_dir / "mlp" / "metrics.json").read_text(encoding="utf-8")
    assert str(artifacts_dir) not in raw
    assert str(artifacts_dir.resolve()) not in raw
    saved_path = metrics["saved_model_path"]
    assert saved_path == "artifacts/mlp/model.keras"
    assert not saved_path.startswith("/") and ":" not in saved_path and "\\" not in saved_path


# ============================================================ history.json 与 train_log.txt
def test_history_与_train_log_每轮各记录一条(trained):
    artifacts_dir, _ = trained
    history = json.loads((artifacts_dir / "mlp" / "history.json").read_text(encoding="utf-8"))
    for key in ("accuracy", "loss", "val_accuracy", "val_loss", "lr", "epoch_time_s"):
        assert key in history, f"history.json 缺少字段：{key}"
        assert len(history[key]) == 1, f"{key} 长度应为 1（只训练 1 个 epoch）"
        assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in history[key]), key
    assert 0.8 <= history["accuracy"][0] <= 1.0
    assert history["loss"][0] > 0.0
    assert 0.8 <= history["val_accuracy"][0] <= 1.0
    assert history["val_loss"][0] > 0.0
    assert history["lr"][0] == pytest.approx(1e-3)
    assert history["epoch_time_s"][0] > 0.0

    lines = (artifacts_dir / "mlp" / "train_log.txt").read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == LOG_HEADER
    assert len(lines) == 2, "应为表头 + 1 个 epoch 的数据行"
    row = lines[1].split(",")
    assert len(row) == 7
    assert row[0] == "1"
    assert float(row[1]) == pytest.approx(history["loss"][0], abs=1e-4)  # train_loss
    assert float(row[2]) == pytest.approx(history["accuracy"][0], abs=1e-4)  # train_acc
    assert float(row[3]) == pytest.approx(history["val_loss"][0], abs=1e-4)  # val_loss
    assert float(row[4]) == pytest.approx(history["val_accuracy"][0], abs=1e-4)  # val_acc
    assert float(row[5]) == pytest.approx(1e-3)  # lr
    assert float(row[6]) > 0.0  # epoch_time_s


# ============================================================ 落盘模型
def test_落盘模型可加载并能在测试集上前向推理(trained):
    artifacts_dir, metrics = trained
    model = keras.models.load_model(artifacts_dir / "mlp" / "model.keras")
    assert tuple(model.input_shape) == (None, 28, 28, 1)
    assert tuple(model.output_shape) == (None, 10)
    assert model.count_params() == metrics["params_total"]

    # 用前 2000 张测试集复核：准确率应与 metrics 同一量级（远高于 0.8）
    split = data.load_mnist_split(seed=config.SEED)
    result = model.evaluate(split.x_test[:2000], split.y_test[:2000], batch_size=256, verbose=0)
    acc = float(result[1]) if isinstance(result, (list, tuple)) else float(result)
    assert 0.8 <= acc <= 1.0


# ============================================================ 跳过逻辑与 CLI
def test_已有产物时跳过训练直接返回已有_metrics(trained, monkeypatch, capsys):
    artifacts_dir, metrics = trained
    monkeypatch.setattr(train_module, "ARTIFACTS_DIR", artifacts_dir)
    again = train_module.train_model("mlp", epochs=5, batch_size=64, augment=False)  # 未传 force
    assert again == metrics, "未强制重训时应原样返回已有 metrics（不改变 epochs_run）"
    assert again["epochs_run"] == 1
    assert "跳过" in capsys.readouterr().out


def test_未知模型名在加载数据前即报错():
    with pytest.raises(ValueError, match="未知模型名"):
        train_module.train_model("not-a-model", epochs=1)


def test_cli_参数正确透传给_train_model(monkeypatch):
    captured = {}

    def fake_train_model(**kwargs):
        captured.update(kwargs)
        return {"model": kwargs["model_name"]}

    monkeypatch.setattr(train_module, "train_model", fake_train_model)
    code = train_module.main(
        [
            "--model",
            "cnn",
            "--epochs",
            "30",
            "--batch-size",
            "64",
            "--seed",
            "7",
            "--lr",
            "0.0005",
            "--no-augment",
            "--patience",
            "5",
            "--force",
        ]
    )
    assert code == 0
    assert captured == {
        "model_name": "cnn",
        "epochs": 30,
        "batch_size": 64,
        "seed": 7,
        "lr": 0.0005,
        "augment": False,
        "patience": 5,
        "force": True,
    }


def test_cli_非法模型名被_argparse_拒绝(capsys):
    with pytest.raises(SystemExit) as excinfo:
        train_module.main(["--model", "not-a-model"])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_cli_训练异常返回非零退出码(monkeypatch, capsys):
    def boom(**kwargs):
        raise RuntimeError("模拟训练失败")

    monkeypatch.setattr(train_module, "train_model", boom)
    assert train_module.main(["--model", "mlp"]) == 1
    captured = capsys.readouterr()
    assert "训练失败" in captured.err and "模拟训练失败" in captured.err
