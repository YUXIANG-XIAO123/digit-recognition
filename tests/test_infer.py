"""推理封装单元测试：全部使用临时目录里的小模型（随机权重），不依赖真实训练产物与 MNIST。

覆盖：产物发现（available_models / model_accuracy）、空图短路、single / tta / ensemble 三种模式、
集成排序（准确率降序、同分按注册顺序、缺指标排最后）、错误提示与 predict_batch。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitrec import config, infer, paths, preprocess
from digitrec.infer import MODES, PredictionResult, Predictor, available_models, model_accuracy
from digitrec.models import build_model


# ============================================================ 合成图像与临时产物
def _draw_one(size: int = 280, height: int = 200, bar: int = 40, base: int = 30) -> Image.Image:
    """在 ``size×size`` 白底上画一个黑色“1”（粗竖笔 + 底座），与 test_preprocess 的合成方法一致。"""
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    x = (size - bar) // 2
    y = (size - height) // 2
    draw.rectangle([x, y, x + bar - 1, y + height - 1], fill=0)  # 竖笔
    draw.rectangle([x - base, y + height - bar // 2, x + bar - 1 + base, y + height - 1], fill=0)  # 底座
    return img


def _save_model(root: Path, name: str, accuracy: float) -> None:
    """在 ``root/<name>/`` 下保存随机权重的小模型与只含 test_accuracy 的 metrics.json。"""
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    build_model(name).save(out_dir / "model.keras")  # Keras 3 允许未编译模型直接保存
    metrics = {"model": name, "test_accuracy": accuracy}
    (out_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def _copy_model_with_metrics(root: Path, name: str, accuracy: float | None, source: Path) -> None:
    """把已有权重文件复制到 ``root/<name>/model.keras`` 并按需写 metrics.json（用于排序测试，省去重建模型）。"""
    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out_dir / "model.keras")
    if accuracy is not None:
        (out_dir / "metrics.json").write_text(
            json.dumps({"model": name, "test_accuracy": accuracy}), encoding="utf-8"
        )


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """临时产物目录：mlp（test_accuracy=0.95）与 minivgg（0.97）两个随机权重小模型。"""
    root = tmp_path_factory.mktemp("artifacts")
    _save_model(root, "mlp", 0.95)
    _save_model(root, "minivgg", 0.97)
    return root


def _assert_digit_result(
    result: PredictionResult, model_name: str | None = None, mode: str | None = None
) -> None:
    """断言一张有效数字图的识别结果字段完整、数值合法。"""
    assert isinstance(result, PredictionResult), f"应返回 PredictionResult，实际 {type(result).__name__}"
    assert result.is_empty is False, "有效数字图不应标记为空图"
    assert isinstance(result.digit, int) and 0 <= result.digit <= 9, f"digit 应为 0..9 的整数，实际 {result.digit!r}"
    assert 0.0 <= result.confidence <= 1.0, f"confidence 应在 [0, 1]，实际 {result.confidence}"
    assert result.probabilities.shape == (config.NUM_CLASSES,) and result.probabilities.dtype == np.float32
    assert float(result.probabilities.sum()) == pytest.approx(1.0, abs=1e-4), (
        f"10 类概率之和应约等于 1，实际 {float(result.probabilities.sum()):.6f}"
    )
    assert len(result.top3) == 3, f"top3 应含 3 项，实际 {result.top3}"
    digits = [d for d, _ in result.top3]
    probs = [p for _, p in result.top3]
    assert len(set(digits)) == 3 and all(isinstance(d, int) and 0 <= d <= 9 for d in digits), f"top3 数字异常：{digits}"
    assert probs == sorted(probs, reverse=True), f"top3 应按概率降序：{result.top3}"
    assert result.top3[0][0] == result.digit, "top3 第一项的数字应等于 digit"
    assert result.top3[0][1] == pytest.approx(result.confidence, abs=1e-6), "top3 第一项的概率应等于 confidence"
    assert result.elapsed_ms > 0, f"识别耗时 elapsed_ms 应大于 0，实际 {result.elapsed_ms}"
    assert isinstance(result.model_name, str) and result.model_name
    if model_name is not None:
        assert result.model_name == model_name, f"model_name 应为 {model_name}，实际 {result.model_name}"
    if mode is not None:
        assert result.mode == mode and result.mode in MODES, f"mode 应为 {mode}，实际 {result.mode}"


# ============================================================ 产物发现
def test_available_models_按注册顺序返回已有模型(artifacts, tmp_path):
    names = available_models(models_dir=artifacts)
    assert names == ["mlp", "minivgg"], f"应按 MODEL_NAMES 顺序返回已有权重的模型，实际 {names}"
    assert available_models(tmp_path) == [], "空目录应返回空列表"
    assert available_models(artifacts / "不存在") == [], "不存在的目录应返回空列表"


def test_model_accuracy_读取指标与缺失情况(artifacts, tmp_path):
    assert model_accuracy("mlp", artifacts) == pytest.approx(0.95), "应读到 mlp 的 test_accuracy=0.95"
    assert model_accuracy("minivgg", artifacts) == pytest.approx(0.97), "应读到 minivgg 的 test_accuracy=0.97"
    assert model_accuracy("cnn", artifacts) is None, "没有 metrics.json 的模型应返回 None"
    assert model_accuracy("不存在", artifacts) is None, "未注册的模型名应返回 None"

    # 坏 JSON / 非数值 / null → 一律返回 None，不抛异常
    bad_dir = tmp_path / "mlp"
    bad_dir.mkdir()
    bad_metrics = bad_dir / "metrics.json"
    for content in ("{不是合法 JSON", json.dumps({"test_accuracy": "高"}), json.dumps({"test_accuracy": None}), "[]"):
        bad_metrics.write_text(content, encoding="utf-8")
        assert model_accuracy("mlp", tmp_path) is None, f"非法 metrics.json 应返回 None：{content}"


def test_默认产物目录取自_paths_且可被替换(artifacts, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS_DIR", artifacts)  # 模拟默认 artifacts 目录
    assert available_models() == ["mlp", "minivgg"], "不传 models_dir 时应使用 paths.ARTIFACTS_DIR"
    assert model_accuracy("minivgg") == pytest.approx(0.97)
    result = Predictor("mlp").predict(_draw_one())  # 未显式传 models_dir
    _assert_digit_result(result, model_name="mlp", mode="single")


# ============================================================ 空图短路
def test_空白图返回空结果且不加载模型(artifacts):
    predictor = Predictor("mlp", models_dir=artifacts)
    assert predictor._models == {}, "构造 Predictor 时不应加载模型（懒加载）"

    blank = Image.new("L", (120, 90), 255)  # 全白空白图
    result = predictor.predict(blank)
    assert result.is_empty is True, "空白图应标记 is_empty=True"
    assert result.digit == -1 and result.confidence == 0.0, "空图 digit 应为 -1、confidence 应为 0"
    assert result.probabilities.shape == (10,) and result.probabilities.dtype == np.float32
    assert not float(result.probabilities.any()), "空图概率应全 0"
    assert result.top3 == [], "空图 top3 应为空列表"
    assert result.model_name == "mlp" and result.mode == "single", "空图也应照填 model_name / mode"
    assert 0.0 <= result.elapsed_ms < 100.0, f"空图只做预处理，耗时应接近 0，实际 {result.elapsed_ms}ms"
    assert predictor._models == {}, "空图不应触发任何模型加载"
    assert result.is_low_confidence() is True, "空图应被判定为低置信度（提示可能不是数字）"

    # 集成模式下的空图同样直接返回，不加载任何模型
    ens = predictor.predict(blank, mode="ensemble")
    assert ens.is_empty is True and ens.digit == -1 and ens.mode == "ensemble"
    assert ens.model_name == "mlp", "空图未加载模型，model_name 应填 Predictor 的模型名"
    assert predictor._models == {}

    # numpy 纯黑图（黑底无笔画）与全透明图也应判定为空图
    for empty_input in (np.zeros((60, 60), dtype=np.uint8), Image.new("RGBA", (50, 50), (0, 0, 0, 0))):
        empty_result = predictor.predict(empty_input)
        assert empty_result.is_empty is True and empty_result.digit == -1
        assert not float(empty_result.probabilities.any())
    assert predictor._models == {}, "空图识别后仍不应加载模型"


# ============================================================ single / tta
def test_单模型识别合成数字图_字段合法(artifacts):
    predictor = Predictor("mlp", models_dir=artifacts)
    image = _draw_one()
    result = predictor.predict(image)
    _assert_digit_result(result, model_name="mlp", mode="single")
    assert result.top_digit() == result.digit
    assert list(predictor._models) == ["mlp"], "推理后应缓存已加载的模型"

    # numpy 数组输入（同一张图的像素）应与 PIL 输入结果一致
    result_np = predictor.predict(np.array(image))
    _assert_digit_result(result_np, model_name="mlp", mode="single")
    assert result_np.digit == result.digit, "同一张图的 PIL 与 ndarray 输入应得到同一 Top-1"
    assert np.allclose(result_np.probabilities, result.probabilities, atol=1e-5)

    # 再次调用复用缓存，不重复加载
    predictor.predict(image)
    assert list(predictor._models) == ["mlp"], "重复识别应复用缓存的模型"


def test_single_与_tta_模式均返回合法结果并核对_TTA_平均语义(artifacts):
    predictor = Predictor("mlp", models_dir=artifacts)
    image = _draw_one()
    single = predictor.predict(image, mode="single")
    tta = predictor.predict(image, mode="tta")
    _assert_digit_result(single, model_name="mlp", mode="single")
    _assert_digit_result(tta, model_name="mlp", mode="tta")

    # TTA 的概率应等于 7 个视图概率的平均（与 preprocess.make_tta_views 对应）
    model = predictor._load_model("mlp")
    views = preprocess.make_tta_views(preprocess.preprocess_image(image))
    assert len(views) == 7, "TTA 应使用 7 个视图"
    expected = np.mean([predictor._predict_probs(model, view) for view in views], axis=0)
    assert np.allclose(tta.probabilities, expected, atol=1e-6), "TTA 概率应为 7 个视图概率的平均值"

    # 默认模式取构造参数 default_mode
    default_tta = Predictor("mlp", default_mode="tta", models_dir=artifacts).predict(image)
    assert default_tta.mode == "tta" and default_tta.model_name == "mlp"
    assert np.allclose(default_tta.probabilities, tta.probabilities, atol=1e-6), "default_mode='tta' 应等价于显式传 mode='tta'"


# ============================================================ ensemble
def test_ensemble_两模型软投票(artifacts):
    predictor = Predictor("mlp", default_mode="ensemble", models_dir=artifacts)
    image = _draw_one()
    result = predictor.predict(image)
    _assert_digit_result(result, mode="ensemble")
    assert result.model_name == "ensemble(minivgg+mlp)", (
        f"应按准确率降序排列集成成员（0.97 的 minivgg 在前），实际 {result.model_name}"
    )
    assert set(predictor._models) == {"mlp", "minivgg"}, "集成应使用临时目录里的两个模型"

    # 软投票 = 各成员模型概率的平均
    x28 = preprocess.preprocess_image(image)
    p_mlp = predictor._predict_probs(predictor._load_model("mlp"), x28)
    p_vgg = predictor._predict_probs(predictor._load_model("minivgg"), x28)
    expected = (p_mlp + p_vgg) / 2.0
    assert np.allclose(result.probabilities, expected, atol=1e-6), "集成概率应为成员模型概率的平均（软投票）"


def test_ensemble_按准确率取前三_同分按注册顺序_缺指标排最后(artifacts, tmp_path):
    source = artifacts / "mlp" / "model.keras"
    # 五个模型权重都存在，但准确率不同：miniresnet 没有 metrics.json；mlp 与 minivgg 同为 0.97
    accuracies = {"mlp": 0.97, "lenet5": 0.90, "cnn": 0.99, "minivgg": 0.97, "miniresnet": None}
    for name, acc in accuracies.items():
        _copy_model_with_metrics(tmp_path, name, acc, source)

    assert available_models(tmp_path) == list(config.MODEL_NAMES), "五个模型权重齐全时应全部列出"
    predictor = Predictor("mlp", models_dir=tmp_path)
    assert predictor.ensemble_models() == ["cnn", "mlp", "minivgg"], (
        f"应取准确率最高的 3 个；同分按 MODEL_NAMES 顺序（mlp 在 minivgg 前）；无指标排最后。实际 {predictor.ensemble_models()}"
    )

    result = predictor.predict(_draw_one(), mode="ensemble")
    _assert_digit_result(result, mode="ensemble")
    assert result.model_name == "ensemble(cnn+mlp+minivgg)", f"集成成员应为前三个模型，实际 {result.model_name}"
    assert set(predictor._models) == {"cnn", "mlp", "minivgg"}, "只应加载参与集成的三个模型（lenet5 / miniresnet 不加载）"


def test_ensemble_无可用模型时报中文错误(tmp_path):
    predictor = Predictor("mlp", default_mode="ensemble", models_dir=tmp_path)
    with pytest.raises((FileNotFoundError, RuntimeError), match="没有可用的模型权重"):
        predictor.predict(_draw_one())
    assert predictor._models == {}, "无可用模型时不应缓存任何模型"


# ============================================================ 参数与错误处理
def test_非法模式抛_ValueError(artifacts):
    image = _draw_one()
    predictor = Predictor("mlp", models_dir=artifacts)
    with pytest.raises(ValueError) as excinfo:
        predictor.predict(image, mode="bogus")
    message = str(excinfo.value)
    assert "推理模式" in message and all(m in message for m in MODES), f"错误信息应列出可选模式：{message}"
    with pytest.raises(ValueError, match="推理模式"):
        Predictor("mlp", default_mode="bogus", models_dir=artifacts)
    with pytest.raises(ValueError, match="推理模式"):
        predictor.predict_batch([image], mode="bogus")
    assert predictor._models == {}, "非法模式应在预处理与加载模型之前就被拒绝"


def test_非法模型名格式被拒绝(artifacts):
    for bad in ("", ".", "..", "a/b", "x\\y"):
        with pytest.raises(ValueError, match="非法的模型名"):
            Predictor(bad, models_dir=artifacts)


def test_缺失权重抛_FileNotFoundError_并提示补救命令(artifacts):
    image = _draw_one()
    predictor = Predictor("nonexistent_name", models_dir=artifacts)
    with pytest.raises(FileNotFoundError) as excinfo:
        predictor.predict(image)
    message = str(excinfo.value)
    assert "未找到模型权重" in message and "nonexistent_name" in message, f"应指明缺失的模型与期望路径：{message}"
    assert "python -m digitrec.train --model nonexistent_name" in message, f"应给出补救命令：{message}"
    assert predictor._models == {}, "加载失败时不应写入缓存"

    # 已注册但没有产物的模型（临时目录里没有 cnn）
    with pytest.raises(FileNotFoundError, match="python -m digitrec.train --model cnn"):
        Predictor("cnn", models_dir=artifacts).predict(image)


def test_损坏权重文件抛_RuntimeError_带中文提示(tmp_path):
    bad_dir = tmp_path / "cnn"
    bad_dir.mkdir()
    (bad_dir / "model.keras").write_text("这不是一个合法的 Keras 模型文件", encoding="utf-8")
    predictor = Predictor("cnn", models_dir=tmp_path)
    with pytest.raises(RuntimeError) as excinfo:
        predictor.predict(_draw_one())
    message = str(excinfo.value)
    assert "加载模型失败" in message and "python -m digitrec.train --model cnn" in message, f"提示信息不完整：{message}"
    assert predictor._models == {}, "加载失败时不应写入缓存"


# ============================================================ 批量识别与便捷函数
def test_predict_batch_返回与输入等长的结果列表(artifacts):
    predictor = Predictor("mlp", models_dir=artifacts)
    images = [_draw_one(), Image.new("L", (80, 80), 255), np.array(_draw_one(size=240, height=160))]
    results = predictor.predict_batch(images)
    assert len(results) == 3, f"3 张图应返回 3 个结果，实际 {len(results)}"
    assert all(isinstance(r, PredictionResult) for r in results)
    assert [r.is_empty for r in results] == [False, True, False], "第 2 张空白图应标记为 is_empty"
    assert all(r.mode == "single" for r in results)
    _assert_digit_result(results[0], model_name="mlp", mode="single")
    _assert_digit_result(results[2], model_name="mlp", mode="single")

    # 批量结果应与逐张调用一致
    again = predictor.predict(images[0])
    assert again.digit == results[0].digit
    assert np.allclose(again.probabilities, results[0].probabilities, atol=1e-6)
    assert predictor.predict_batch([], mode="tta") == [], "空输入应返回空列表"


def test_模块级_predict_便捷函数(artifacts, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS_DIR", artifacts)
    result = infer.predict(_draw_one(), model_name="mlp", mode="tta")
    _assert_digit_result(result, model_name="mlp", mode="tta")
    with pytest.raises(FileNotFoundError):
        infer.predict(_draw_one(), model_name="cnn", mode="single")  # 临时目录里没有 cnn 权重
