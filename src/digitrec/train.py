"""训练入口：固定种子 / 分层验证 / 轻量增强 / 最优权重保存 / 早停 / 降学习率 / 产物落盘。

单模型训练产物（``artifacts/<model>/``）：
    model.keras    按 val_accuracy 保存的最优模型（训练结束后回载它做最终测试）
    history.json   fit 历史：accuracy / val_accuracy / loss / val_loss 以及自定义的 lr / epoch_time_s
    metrics.json   最终测试指标与训练配置（字段见 ``train_model``，不写本机绝对路径）
    train_log.txt  每轮训练日志（CSV：epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_s）

命令行用法（在仓库根目录，需让 ``src`` 在 ``sys.path``，例如 Git Bash 下 ``PYTHONPATH=src``）::

    PYTHONPATH=src python -m digitrec.train --model cnn --epochs 30
    PYTHONPATH=src python -m digitrec.train --model mlp --epochs 1 --batch-size 128 --no-augment

实现要点：
- ``train_model`` 通过模块级 ``ARTIFACTS_DIR``（来自 ``paths.py``）定位产物目录，便于测试替换；
- 训练集用 ``tf.data`` 打乱（固定 seed）并按需做 ±2px 平移 / ±10° 旋转增强，验证集保持固定顺序；
- 回调顺序：逐轮日志 → ModelCheckpoint（val_accuracy 最优）→ EarlyStopping（恢复最优权重）→
  ReduceLROnPlateau（val_loss 停滞 2 轮学习率减半，下限 ``min_lr``）；
- 训练结束后从 ``model.keras`` 回载最优权重，再在 10,000 张测试集上评估一次。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import tensorflow as tf
from tensorflow import keras

from . import config, data, paths
from .complexity import count_parameters
from .models import build_model, get_model_info
from .paths import PROJECT_ROOT

# ---------------------------------------------------------------- 常量
ARTIFACTS_DIR = paths.ARTIFACTS_DIR  # 训练产物根目录（artifacts/），按模型分目录存放
DEFAULT_LR = 1e-3  # Adam 初始学习率
LR_FACTOR = 0.5  # ReduceLROnPlateau 每次衰减的倍率
LR_PATIENCE = 2  # val_loss 连续多少轮不降就衰减学习率（固定为 2 轮）
EVAL_BATCH_SIZE = 256  # 测试集评估批大小
_LOG_COLUMNS = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_s")


# ============================================================ 小工具
def _to_float(value: Any) -> float:
    """把日志中的标量（float / np.float32 / tf.Tensor）转成 Python float；None 或无法转换 → nan。"""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """以 UTF-8、保留中文、缩进 2 写出 JSON。"""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _display_path(path: Path) -> str:
    """转成相对仓库根的 POSIX 路径；不在仓库内时退回 ``artifacts/<模型>/<文件名>``，不写本机绝对路径。"""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return f"artifacts/{path.parent.name}/{path.name}"


# ============================================================ 逐轮日志回调
class _EpochLogger(keras.callbacks.Callback):
    """每个 epoch 结束时：打印一行摘要，并把训练指标追加写入 ``train_log.txt``。

    同时记录每轮耗时（``epoch_times``）与该轮实际使用的学习率（``learning_rates``），
    供 ``history.json`` 与 ``metrics.json`` 汇总使用。
    """

    def __init__(self, log_path: Path):
        super().__init__()
        self.log_path = Path(log_path)
        self.epoch_times: list[float] = []
        self.learning_rates: list[float] = []
        self._epoch_start = 0.0

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs or {}
        elapsed = time.perf_counter() - self._epoch_start
        # 该轮实际使用的学习率（ReduceLROnPlateau 在日志回调之后才可能衰减它）
        lr = _to_float(self.model.optimizer.learning_rate)
        train_loss = _to_float(logs.get("loss"))
        train_acc = _to_float(logs.get("accuracy", logs.get("acc")))
        val_loss = _to_float(logs.get("val_loss"))
        val_acc = _to_float(logs.get("val_accuracy", logs.get("val_acc")))
        self.epoch_times.append(elapsed)
        self.learning_rates.append(lr)

        # 追加一行 CSV：epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time_s
        row = (
            f"{epoch + 1},{train_loss:.6f},{train_acc:.6f},{val_loss:.6f},{val_acc:.6f},"
            f"{lr:.8f},{elapsed:.3f}"
        )
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(row + "\n")
        total = self.params.get("epochs", "?")
        print(
            f"[{self.model.name}] epoch {epoch + 1}/{total}  loss={train_loss:.4f} acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  lr={lr:.6g}  {elapsed:.1f}s",
            flush=True,
        )


# ============================================================ 训练主流程
def train_model(
    model_name: str,
    epochs: int = config.DEFAULT_EPOCHS,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    seed: int = config.SEED,
    lr: float = DEFAULT_LR,
    augment: bool = True,
    patience: int = 3,
    min_lr: float = 1e-5,
    force: bool = False,
) -> dict[str, Any]:
    """训练单个模型并把模型 / 历史 / 指标 / 日志写入 ``artifacts/<model_name>/``，返回 metrics 字典。

    参数
    ----
    model_name : 模型名，必须是 ``config.MODEL_NAMES`` 之一（未知时抛 ValueError 并列出可选值）
    epochs : 最大训练轮数（EarlyStopping 可能提前结束）
    batch_size : 批大小
    seed : 全局随机种子（数据划分、打乱、增强、参数初始化）
    lr : Adam 初始学习率
    augment : 是否对训练集做轻量增强（±2px 平移、±10° 旋转）；验证/测试集不增强
    patience : EarlyStopping 的耐心轮数（监控 val_accuracy，恢复最优权重）
    min_lr : ReduceLROnPlateau 的学习率下限
    force : 为 True 时忽略已有产物强制重新训练；否则若 ``model.keras`` 与 ``metrics.json`` 均已存在，
            直接返回已有 metrics 并打印提示

    返回
    ----
    dict：metrics 字段包括 model / display_name / seed / epochs_requested / epochs_run / batch_size /
    lr / augment / patience / min_lr / params_total / params_trainable / params_non_trainable /
    test_accuracy / test_loss / best_val_accuracy / train_time_s / avg_epoch_time_s /
    saved_model_path / tensorflow_version / keras_version / finished_at。
    """
    info = get_model_info(model_name)  # 未知模型名在此抛出 ValueError
    epochs = int(epochs)
    batch_size = int(batch_size)
    seed = int(seed)
    patience = int(patience)
    if epochs < 1:
        raise ValueError(f"epochs 应为正整数，实际为 {epochs}")
    if patience < 0:
        raise ValueError(f"patience 不能为负数，实际为 {patience}")

    out_dir = Path(ARTIFACTS_DIR) / model_name
    model_path = out_dir / "model.keras"
    history_path = out_dir / "history.json"
    metrics_path = out_dir / "metrics.json"
    log_path = out_dir / "train_log.txt"

    # ---- 已有产物且不强制重训：直接复用（metrics.json 缺失时继续训练补齐）
    if not force and model_path.is_file() and metrics_path.is_file():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"[跳过] {model_name} 已有训练产物（{_display_path(model_path)}），如需重新训练请加 --force")
        return existing

    paths.ensure_dir(out_dir)
    config.set_seed(seed)  # Python / NumPy / TensorFlow 统一种子

    # ---- 数据：分层划分验证集；训练集打乱 + 可选增强，验证集固定顺序
    split = data.load_mnist_split(seed=seed)
    train_ds = data.make_tf_dataset(
        split.x_train,
        split.y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        augment=augment,
    )
    val_ds = data.make_tf_dataset(split.x_val, split.y_val, batch_size=batch_size)

    # ---- 模型：build_model 返回未编译结构，这里统一用 Adam + 稀疏交叉熵编译
    model = build_model(model_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(
        f"[训练] {info['display_name']}（{model_name}）seed={seed} epochs={epochs} batch_size={batch_size} "
        f"lr={lr:g} augment={augment} patience={patience}"
    )
    print(f"[模型] 参数量={model.count_params():,}  产物目录={_display_path(out_dir)}")

    # ---- 日志：本次训练重写表头，之后每个 epoch 由回调追加一行
    log_path.write_text(",".join(_LOG_COLUMNS) + "\n", encoding="utf-8")

    # ---- 回调：逐轮日志 → 保存 val_accuracy 最优模型 → 早停（恢复最优权重）→ 学习率衰减
    epoch_logger = _EpochLogger(log_path)
    callbacks = [
        epoch_logger,
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=LR_FACTOR,
            patience=LR_PATIENCE,
            min_lr=min_lr,
            verbose=0,
        ),
    ]

    # ---- 训练（verbose=0，由 _EpochLogger 每轮打印一行，便于日志对齐）
    fit_start = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=0)
    train_time_s = time.perf_counter() - fit_start

    # ---- 保存训练历史（fit 指标 + 每轮学习率 / 耗时）
    hist_dict: dict[str, list[Any]] = {
        key: [_to_float(v) for v in values] for key, values in history.history.items()
    }
    hist_dict["lr"] = [float(v) for v in epoch_logger.learning_rates]
    hist_dict["epoch_time_s"] = [round(float(v), 3) for v in epoch_logger.epoch_times]
    _write_json(history_path, hist_dict)

    epochs_run = len(hist_dict.get("loss", []))
    val_acc_hist = hist_dict.get("val_accuracy", [])
    best_val_acc = max(val_acc_hist) if val_acc_hist else float("nan")

    # ---- 回载 val_accuracy 最优的模型（checkpoint 一定在首个 epoch 结束时生成）→ 测试集评估一次
    if model_path.is_file():
        model = keras.models.load_model(model_path)
    eval_result = model.evaluate(
        split.x_test, split.y_test, batch_size=EVAL_BATCH_SIZE, verbose=0, return_dict=True
    )
    if isinstance(eval_result, dict):  # Keras 3 默认返回 {"accuracy": ..., "loss": ...}
        test_loss = _to_float(eval_result.get("loss"))
        if "accuracy" in eval_result:
            test_acc = _to_float(eval_result["accuracy"])
        else:
            others = [v for k, v in eval_result.items() if k != "loss"]
            test_acc = _to_float(others[0]) if others else float("nan")
    else:  # 兼容 evaluate 返回 [loss, accuracy] 列表的情况
        values = list(eval_result) if isinstance(eval_result, (list, tuple)) else [eval_result]
        test_loss = _to_float(values[0]) if values else float("nan")
        test_acc = _to_float(values[1]) if len(values) > 1 else float("nan")

    # ---- 汇总指标（路径相对仓库根，不含本机绝对路径）
    params = count_parameters(model)
    avg_epoch_time_s = train_time_s / epochs_run if epochs_run > 0 else float("nan")
    metrics: dict[str, Any] = {
        "model": model_name,
        "display_name": info["display_name"],
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_run": epochs_run,
        "batch_size": batch_size,
        "lr": float(lr),
        "augment": bool(augment),
        "patience": patience,
        "min_lr": float(min_lr),
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "params_non_trainable": params["non_trainable"],
        "test_accuracy": round(test_acc, 6),
        "test_loss": round(test_loss, 6),
        "best_val_accuracy": round(best_val_acc, 6),
        "train_time_s": round(train_time_s, 3),
        "avg_epoch_time_s": round(avg_epoch_time_s, 3),
        "saved_model_path": _display_path(model_path),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(metrics_path, metrics)
    print(
        f"[完成] {model_name}: test_acc={metrics['test_accuracy']:.4f} test_loss={metrics['test_loss']:.4f} "
        f"best_val_acc={metrics['best_val_accuracy']:.4f} epochs={epochs_run}/{epochs} "
        f"time={metrics['train_time_s']:.1f}s params={metrics['params_total']:,} -> {metrics['saved_model_path']}"
    )
    return metrics


# ============================================================ 命令行入口
def main(argv: list[str] | None = None) -> int:
    """CLI：``python -m digitrec.train --model cnn --epochs 30``；成功返回 0，失败打印中文错误并返回 1。"""
    parser = argparse.ArgumentParser(
        prog="python -m digitrec.train",
        description="训练单个手写数字识别模型，产物保存到 artifacts/<model>/（离线读取本地 MNIST 缓存）",
    )
    parser.add_argument("--model", required=True, choices=list(config.MODEL_NAMES), help="模型名称")
    parser.add_argument(
        "--epochs", type=int, default=config.DEFAULT_EPOCHS, help=f"最大训练轮数（默认 {config.DEFAULT_EPOCHS}）"
    )
    parser.add_argument(
        "--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE, help=f"批大小（默认 {config.DEFAULT_BATCH_SIZE}）"
    )
    parser.add_argument("--seed", type=int, default=config.SEED, help=f"随机种子（默认 {config.SEED}）")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help=f"Adam 初始学习率（默认 {DEFAULT_LR:g}）")
    parser.add_argument("--no-augment", action="store_true", help="关闭随机平移/旋转数据增强")
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="早停耐心轮数：val_accuracy 连续这么多轮不提升即停止并恢复最优权重（默认 3）",
    )
    parser.add_argument("--force", action="store_true", help="忽略已有产物，强制重新训练")
    args = parser.parse_args(argv)

    try:
        train_model(
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            lr=args.lr,
            augment=not args.no_augment,
            patience=args.patience,
            force=args.force,
        )
    except Exception as exc:  # CLI 不裸抛异常：给出中文错误提示并以非零退出码结束
        print(f"[错误] 训练失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
