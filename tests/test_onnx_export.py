"""ONNX 导出与 ONNX Runtime 推理回路的快速测试（临时目录，不依赖真实训练产物）。"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from digitrec import config
from digitrec.infer import Predictor, _OnnxModel, available_models
from digitrec.models import build_model
from digitrec.onnx_export import export_model


def _draw_one(size: int = 200) -> Image.Image:
    """在白底上画一个粗黑数字 1，作为非空输入。"""
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    draw.line([(size // 2, size // 5), (size // 2, size * 4 // 5)], fill=0, width=max(4, size // 12))
    return img


def _make_artifacts(root: Path) -> None:
    folder = root / "mlp"
    folder.mkdir(parents=True, exist_ok=True)
    model = build_model("mlp")
    model.save(folder / "model.keras")
    (folder / "metrics.json").write_text('{"test_accuracy": 0.95}', encoding="utf-8")


def test_export_model_生成_onnx_与元数据(tmp_path):
    _make_artifacts(tmp_path)
    meta = export_model("mlp", models_dir=tmp_path, verify_samples=0)
    onnx_path = tmp_path / "mlp" / "model.onnx"
    assert onnx_path.is_file() and onnx_path.stat().st_size > 1000, "应生成非空 model.onnx"
    assert meta["model"] == "mlp" and meta["onnx_size"] == onnx_path.stat().st_size
    meta_path = tmp_path / "mlp" / "onnx_meta.json"
    assert meta_path.is_file(), "应写出 onnx_meta.json"
    # 再次导出（非 force）应直接跳过
    again = export_model("mlp", models_dir=tmp_path)
    assert again.get("skipped") is True


def test_available_models_识别_onnx_与_keras(tmp_path):
    _make_artifacts(tmp_path)
    assert available_models(tmp_path) == ["mlp"], "只有 model.keras 时也应列出"
    export_model("mlp", models_dir=tmp_path, verify_samples=0)
    assert available_models(tmp_path) == ["mlp"], "存在 model.onnx 时应列出"


def test_predictor_优先加载_onnx(tmp_path):
    _make_artifacts(tmp_path)
    export_model("mlp", models_dir=tmp_path, verify_samples=0)
    predictor = Predictor("mlp", models_dir=tmp_path)
    result = predictor.predict(_draw_one())
    assert isinstance(predictor._models.get("mlp"), _OnnxModel), "存在 model.onnx 时应走 ONNX Runtime"
    assert result.digit in range(config.NUM_CLASSES)
    assert 0.0 <= result.confidence <= 1.0
    assert abs(float(result.probabilities.sum()) - 1.0) < 1e-4, "概率分布应归一化"
    assert len(result.top3) == 3
