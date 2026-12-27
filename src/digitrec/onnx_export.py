"""Keras 模型导出为 ONNX（命令行脚本 `scripts/export_onnx.py` 的底层实现）。

用途：
- 打包 Windows exe 时，用 ONNX Runtime 替代庞大的 TensorFlow 运行时（exe 体积从数百 MB 降到几十 MB）；
- ONNX 与 Keras 数值一致（实测最大误差 1e-6 量级），推理速度更快（CPU 单样本约 0.2–2 ms）。

产物：``artifacts/<model>/model.onnx``，旁边写入 ``onnx_meta.json``（导出信息与校验结果）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config, paths


def export_model(
    name: str,
    models_dir: Path | str | None = None,
    opset: int = 15,
    verify_samples: int = 0,
    force: bool = False,
) -> dict:
    """把 ``artifacts/<name>/model.keras`` 导出为 ``model.onnx``，返回导出信息字典。

    verify_samples > 0 时用 MNIST 测试集前 N 张对比 ONNX 与 Keras 输出（准确率与最大概率差）。
    """
    if name not in config.MODEL_NAMES:
        raise ValueError(f"未知模型名：{name!r}，可选：{', '.join(config.MODEL_NAMES)}")
    root = Path(models_dir) if models_dir is not None else paths.ARTIFACTS_DIR
    folder = root / name
    keras_path = folder / "model.keras"
    onnx_path = folder / "model.onnx"
    if not keras_path.is_file():
        raise FileNotFoundError(f"未找到 Keras 权重：{keras_path}，请先训练该模型")
    if onnx_path.is_file() and not force:
        meta = {"model": name, "onnx_path": str(onnx_path), "skipped": True}
        return meta

    # 惰性导入：仅导出时依赖 TensorFlow 与 tf2onnx
    import tensorflow as tf
    import tf2onnx

    t0 = time.perf_counter()
    model = tf.keras.models.load_model(str(keras_path), compile=False)
    input_signature = (tf.TensorSpec((None, config.IMAGE_SIZE, config.IMAGE_SIZE, 1), tf.float32, name="image"),)
    tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=opset,
        output_path=str(onnx_path),
    )
    export_seconds = round(time.perf_counter() - t0, 2)

    meta: dict = {
        "model": name,
        "opset": opset,
        "keras_size": keras_path.stat().st_size,
        "onnx_size": onnx_path.stat().st_size,
        "export_seconds": export_seconds,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "verify_samples": verify_samples,
    }

    if verify_samples > 0:
        meta.update(_verify_onnx(model, onnx_path, verify_samples))

    (folder / "onnx_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _verify_onnx(keras_model, onnx_path: Path, samples: int) -> dict:
    """用 MNIST 测试集前 ``samples`` 张对比 ONNX 与 Keras 的预测与概率最大误差。"""
    import onnxruntime as ort

    from . import data

    (_, _), (x_test, y_test) = data.load_mnist_raw()
    n = max(1, min(int(samples), len(x_test)))
    x = x_test[:n].astype(np.float32).reshape(-1, config.IMAGE_SIZE, config.IMAGE_SIZE, 1) / 255.0
    y = y_test[:n]

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    t0 = time.perf_counter()
    onnx_probs = np.asarray(session.run(None, {input_name: x})[0], dtype=np.float32)
    onnx_ms = round((time.perf_counter() - t0) * 1000.0 / n, 3)
    keras_probs = np.asarray(keras_model(x, training=False).numpy(), dtype=np.float32)

    return {
        "subset_accuracy_keras": float((keras_probs.argmax(1) == y).mean()),
        "subset_accuracy_onnx": float((onnx_probs.argmax(1) == y).mean()),
        "max_abs_diff": float(np.abs(keras_probs - onnx_probs).max()),
        "onnx_ms_per_sample_batch": onnx_ms,
    }


def export_available(
    names: list[str] | None = None,
    models_dir: Path | str | None = None,
    opset: int = 15,
    verify_samples: int = 1000,
    force: bool = False,
) -> list[dict]:
    """批量导出：默认导出所有已训练（存在 model.keras）的模型。"""
    root = Path(models_dir) if models_dir is not None else paths.ARTIFACTS_DIR
    if names is None:
        names = [n for n in config.MODEL_NAMES if (root / n / "model.keras").is_file()]
    results = []
    for name in names:
        results.append(
            export_model(name, models_dir=root, opset=opset, verify_samples=verify_samples, force=force)
        )
    return results


__all__ = ["export_model", "export_available"]
