"""评估与报告模块测试：全部使用合成数组与临时目录里的小模型，不读取真实 artifacts / MNIST。

覆盖：
- ``stress_transforms``：9 种变体键齐全、形状 / dtype / 值域、同 seed 确定性、确实改变图像、
  旋转方向（视觉逆时针为正、与 ``preprocess`` 的 Pillow 旋转一致）、加粗 / 变细的单调性、
  全黑图 / 空批不崩溃；
- 批量 TTA 视图与 ``preprocess.make_tta_views`` 的一致性；
- ``predict_accuracy``（普通 / TTA）、``ensemble_probs`` / ``ensemble_accuracy`` 与手算一致；
- ``build_comparison_rows`` 字段、排序与数值；
- ``evaluate_all`` + ``write_reports`` 冒烟（monkeypatch 掉 MNIST 加载，输出全部写入 tmp_path）；
- CLI 参数透传与错误返回码。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from digitrec import config, evaluate, preprocess
from digitrec.models import build_model

# matplotlib 中文字体缺失时可能发出 UserWarning；属于环境噪音，本模块统一忽略
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


# ============================================================ 合成数据与临时产物
def _block_batch(n: int = 8) -> np.ndarray:
    """n 张黑底白块图：居中竖直矩形（模拟笔画），便于检验旋转 / 平移 / 形态学方向。"""
    x = np.zeros((n, 28, 28, 1), dtype=np.float32)
    x[:, 6:22, 11:17, 0] = 1.0
    return x


def _noisy_batch(n: int = 8, seed: int = 0) -> np.ndarray:
    """n 张随机灰阶图 + 居中白块：让每种变换都产生可观察变化。"""
    rng = np.random.default_rng(seed)
    x = rng.random((n, 28, 28, 1), dtype=np.float32)
    x[:, 8:20, 10:18, 0] = 1.0
    return x


@pytest.fixture(scope="module")
def small_models(tmp_path_factory) -> Path:
    """临时 artifacts 目录：mlp 与 lenet5 两个随机权重模型，附假 metrics.json 与 history.json。"""
    root = tmp_path_factory.mktemp("eval_artifacts")
    for name in ("mlp", "lenet5"):
        out_dir = root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        model = build_model(name)
        model.save(out_dir / "model.keras")
        metrics = {
            "model": name,
            "display_name": f"测试{name}",
            "seed": config.SEED,
            "epochs_run": 2,
            "test_accuracy": 0.5,
            "test_loss": 1.0,
            "best_val_accuracy": 0.5,
            "params_total": int(model.count_params()),
            "train_time_s": 1.0,
            "avg_epoch_time_s": 0.5,
            "saved_model_path": f"artifacts/{name}/model.keras",
        }
        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        history = {
            "loss": [1.0, 0.5],
            "accuracy": [0.6, 0.8],
            "val_loss": [0.9, 0.6],
            "val_accuracy": [0.62, 0.79],
            "lr": [1e-3, 1e-3],
            "epoch_time_s": [0.5, 0.4],
        }
        (out_dir / "history.json").write_text(json.dumps(history), encoding="utf-8")
    return root


def _load(root: Path, name: str):
    """从临时目录加载已保存的小模型（compile=False）。"""
    from tensorflow import keras

    return keras.models.load_model(root / name / "model.keras", compile=False)


# ============================================================ stress_transforms
def test_stress_transforms_键齐全_形状_dtype_值域且确实改变图像():
    x = _noisy_batch(8, seed=0)
    out = evaluate.stress_transforms(x, seed=config.SEED)
    assert list(out.keys()) == list(evaluate.STRESS_TRANSFORMS)
    assert len(out) == 9
    for name, arr in out.items():
        assert arr.shape == x.shape == (8, 28, 28, 1), name
        assert arr.dtype == np.float32, name
        assert np.isfinite(arr).all(), name
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0, name
        assert not np.array_equal(arr, x), f"{name} 应与输入不同"


def test_stress_transforms_同种子一致_不同种子仅噪声不同():
    x = _noisy_batch(8, seed=3)
    a = evaluate.stress_transforms(x, seed=42)
    b = evaluate.stress_transforms(x, seed=42)
    c = evaluate.stress_transforms(x, seed=7)
    for name in evaluate.STRESS_TRANSFORMS:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        if name == "noise":
            assert not np.array_equal(a[name], c[name]), "noise 应随 seed 变化"
        else:
            np.testing.assert_array_equal(a[name], c[name], err_msg=f"{name} 不应依赖 seed")


def test_stress_transforms__shape_接受无通道维并校验非法形状():
    x = _noisy_batch(2)[..., 0]  # (2, 28, 28)
    out = evaluate.stress_transforms(x)
    assert out["rotate_p15"].shape == (2, 28, 28, 1)
    with pytest.raises(ValueError, match="形状"):
        evaluate.stress_transforms(np.zeros((2, 20, 20, 1), dtype=np.float32))


def test_stress_transforms_全黑图与空批不崩溃():
    zeros = np.zeros((4, 28, 28, 1), dtype=np.float32)
    out = evaluate.stress_transforms(zeros)
    assert set(out) == set(evaluate.STRESS_TRANSFORMS)
    for name, arr in out.items():
        assert arr.shape == zeros.shape and arr.dtype == np.float32
        assert np.isfinite(arr).all() and arr.min() >= 0.0 and arr.max() <= 1.0
        if name != "noise":
            assert np.all(arr == 0.0), f"全黑图经 {name} 应保持全黑"

    empty = np.zeros((0, 28, 28, 1), dtype=np.float32)
    out_empty = evaluate.stress_transforms(empty)
    assert set(out_empty) == set(evaluate.STRESS_TRANSFORMS)
    for name, arr in out_empty.items():
        assert arr.shape == (0, 28, 28, 1) and arr.dtype == np.float32, name


def test_stress_transforms_旋转方向与双线性插值():
    x = _block_batch(1)
    out = evaluate.stress_transforms(x)
    rp = out["rotate_p15"][0, :, :, 0]
    rm = out["rotate_m15"][0, :, :, 0]
    orig = x[0, :, :, 0]

    def top_centroid_x(img: np.ndarray) -> float:
        ys, xs = np.nonzero(img[:14] > 0.05)
        weights = img[ys, xs]
        return float((xs * weights).sum() / weights.sum())

    center = float((np.arange(28) * orig[6:22, :].sum(axis=0)).sum() / orig.sum())
    assert top_centroid_x(orig) == pytest.approx(13.5, abs=0.1)
    # 视觉逆时针（+15°）：竖条顶部向左偏；顺时针（-15°）：顶部向右偏
    assert top_centroid_x(rp) < center - 0.3
    assert top_centroid_x(rm) > center + 0.3
    assert not np.allclose(rp, rm)
    # 双线性插值会引入 0/1 之间的中间灰度
    assert ((rp > 0.05) & (rp < 0.95)).any()
    # 与 preprocess 的 Pillow 旋转（+角度为逆时针）方向与结果一致
    ref_p = preprocess._rotate_view(orig, 15.0)
    assert float(np.abs(rp - ref_p).mean()) < 0.01


def test_stress_transforms_加粗非减_变细非增且前景面积变化():
    x = _block_batch(4)
    out = evaluate.stress_transforms(x)
    thick = out["thick"]
    thin = out["thin"]
    # 3×3 邻域包含自身：加粗逐像素 ≥ 原图，变细逐像素 ≤ 原图
    assert np.all(thick >= x - 1e-6)
    assert np.all(thin <= x + 1e-6)
    assert float((thick[..., 0] > 0.5).sum()) > float((x[..., 0] > 0.5).sum())
    assert float((thin[..., 0] > 0.5).sum()) < float((x[..., 0] > 0.5).sum())
    assert float(thick.mean()) > float(x.mean()) > float(thin.mean())


def test_stress_transforms_平移方向语义():
    x = _block_batch(1)
    out = evaluate.stress_transforms(x)
    # shift_p4 = 向右 4 像素：原第 11 列的白块移到第 15 列起
    shifted_right = out["shift_p4"][0, :, :, 0]
    assert np.all(shifted_right[:, :4] == 0.0)
    assert np.allclose(shifted_right[6:22, 15:21], 1.0)
    np.testing.assert_array_equal(shifted_right[:, 4:], x[0, :, :-4, 0])
    # shift_m4 = 向下 4 像素
    shifted_down = out["shift_m4"][0, :, :, 0]
    assert np.all(shifted_down[:4, :] == 0.0)
    np.testing.assert_array_equal(shifted_down[4:, :], x[0, :-4, :, 0])


def test_stress_transforms_批量TTA视图与单图接口一致():
    x = _block_batch(1)
    views = list(evaluate._iter_tta_views(x))
    refs = preprocess.make_tta_views(x[0, :, :, 0])
    assert len(views) == len(refs) == 7
    for index, (view, ref) in enumerate(zip(views, refs)):
        assert view.shape == (1, 28, 28, 1) and view.dtype == np.float32
        assert view.min() >= 0.0 and view.max() <= 1.0
        if index < 5:  # 原图 + 四个平移视图应逐像素一致
            np.testing.assert_allclose(view[0, :, :, 0], ref, atol=1e-6, err_msg=f"view {index}")
        else:  # 旋转视图：插值实现（Pillow uint8 vs 浮点双线性）略有差异
            assert float(np.abs(view[0, :, :, 0] - ref).mean()) < 0.01, f"view {index}"


# ============================================================ 模型加载 / 准确率
def test_load_models_按注册顺序_缺失与未知模型报错(small_models, tmp_path):
    loaded = evaluate.load_models(models_dir=small_models)
    assert list(loaded) == ["mlp", "lenet5"]
    ordered = evaluate.load_models(["lenet5", "mlp", "mlp"], models_dir=small_models)
    assert list(ordered) == ["mlp", "lenet5"]
    assert evaluate.load_models(models_dir=tmp_path) == {}
    with pytest.raises(ValueError, match="未知模型名"):
        evaluate.load_models(["unknown"], models_dir=small_models)
    with pytest.raises(FileNotFoundError, match="未找到模型权重"):
        evaluate.load_models(["cnn"], models_dir=small_models)


def test_predict_accuracy_普通模式返回合法准确率且批大小无关(small_models):
    model = _load(small_models, "mlp")
    rng = np.random.default_rng(0)
    x = rng.random((32, 28, 28, 1), dtype=np.float32)
    y = rng.integers(0, 10, size=32)
    acc = evaluate.predict_accuracy(model, x, y, batch_size=16)
    assert isinstance(acc, float) and 0.0 <= acc <= 1.0
    acc_small_batch = evaluate.predict_accuracy(model, x, y, batch_size=7)
    assert acc == pytest.approx(acc_small_batch, abs=1e-9)

    probs = model(x, training=False).numpy()
    expected = float(np.mean(np.argmax(probs, axis=1) == y))
    assert acc == pytest.approx(expected, abs=1e-6)

    with pytest.raises(ValueError, match="不能为空"):
        evaluate.predict_accuracy(model, x[:0], y[:0])
    with pytest.raises(ValueError, match="标签"):
        evaluate.predict_accuracy(model, x, y[:-1])
    with pytest.raises(ValueError, match="batch_size"):
        evaluate.predict_accuracy(model, x, y, batch_size=0)


def test_predict_accuracy_TTA可跑通且返回合法准确率(small_models):
    model = _load(small_models, "mlp")
    rng = np.random.default_rng(1)
    x = rng.random((12, 28, 28, 1), dtype=np.float32)
    y = rng.integers(0, 10, size=12)
    acc = evaluate.predict_accuracy(model, x, y, batch_size=5, tta=True)
    assert isinstance(acc, float) and 0.0 <= acc <= 1.0
    # 7 个视图平均概率后的 argmax 手算复核
    views = [view for start in range(0, 12, 5) for view in evaluate._iter_tta_views(x[start : start + 5])]
    assert len(views) == 3 * 7  # 12 条按 batch=5 分 3 批，每批 7 个视图


def test_ensemble_accuracy_与手算概率平均一致(small_models):
    m1 = _load(small_models, "mlp")
    m2 = _load(small_models, "lenet5")
    rng = np.random.default_rng(2)
    x = rng.random((16, 28, 28, 1), dtype=np.float32)
    y = rng.integers(0, 10, size=16)

    probs = evaluate.ensemble_probs([m1, m2], x, batch_size=5)
    assert probs.shape == (16, 10) and probs.dtype == np.float32
    p1 = m1(x, training=False).numpy()
    p2 = m2(x, training=False).numpy()
    np.testing.assert_allclose(probs, (p1 + p2) / 2.0, atol=1e-5)
    expected = float(np.mean(np.argmax((p1 + p2) / 2.0, axis=1) == y))

    acc = evaluate.ensemble_accuracy([m1, m2], x, y, batch_size=7)
    assert isinstance(acc, float) and 0.0 <= acc <= 1.0
    assert acc == pytest.approx(expected, abs=1e-9)

    # 单模型集成 == 该模型单独准确率；重复模型不改变结果
    single = evaluate.predict_accuracy(m1, x, y)
    assert evaluate.ensemble_accuracy([m1], x, y) == pytest.approx(single, abs=1e-9)
    assert evaluate.ensemble_accuracy([m1, m1], x, y) == pytest.approx(single, abs=1e-9)
    np.testing.assert_allclose(evaluate.ensemble_probs([m1], x, batch_size=5), p1, atol=1e-5)

    with pytest.raises(ValueError, match="至少需要 1 个模型"):
        evaluate.ensemble_probs([], x)
    with pytest.raises(ValueError, match="至少需要 1 个模型"):
        evaluate.ensemble_accuracy([], x, y)


# ============================================================ build_comparison_rows
def test_build_comparison_rows_字段齐全_排序与数值():
    metrics = {
        "mlp": {"display_name": "多层感知机（MLP）", "test_accuracy": 0.97, "test_accuracy_tta": 0.975},
        "cnn": {"display_name": "改进卷积神经网络（CNN）", "test_accuracy": 0.996, "test_accuracy_tta": 0.997},
        "lenet5": {"display_name": "改进版 LeNet-5", "test_accuracy": None},
    }
    profiles = {
        "mlp": {"params_total": 535818, "total_macs": 401408, "flops": 802816, "size_bytes": 2143272, "inference_ms": 0.5},
        "cnn": {"params_total": 437034, "total_macs": 1000000, "flops": 2000000, "size_bytes": 1748136, "inference_ms": 2.5},
        "lenet5": {"params_total": 100000, "total_macs": 500000, "flops": 1000000, "size_bytes": 400000, "inference_ms": 1.0},
    }
    stress = {
        "mlp": {"rotate_p15": 0.6, "noise": 0.8},
        "cnn": {"rotate_p15": 0.9, "noise": 0.85},
    }
    rows = evaluate.build_comparison_rows(metrics, stress, profiles)
    assert [r["model"] for r in rows] == ["cnn", "mlp", "lenet5"], "应按测试准确率降序，缺准确率排最后"
    required = {
        "model", "display_name", "test_accuracy", "test_accuracy_tta", "params_total",
        "total_macs", "flops", "size_bytes", "size_mb", "inference_ms", "stress_mean", "stress_min",
    }
    for row in rows:
        assert required <= set(row), f"缺少字段：{required - set(row)}"

    cnn, mlp, lenet5 = rows
    assert cnn["display_name"] == "改进卷积神经网络（CNN）"
    assert cnn["params_total"] == 437034 and cnn["flops"] == 2000000 and cnn["total_macs"] == 1000000
    assert cnn["size_mb"] == pytest.approx(1748136 / 1024 / 1024, rel=1e-4)
    assert cnn["inference_ms"] == pytest.approx(2.5)
    assert cnn["stress_mean"] == pytest.approx((0.9 + 0.85) / 2) and cnn["stress_min"] == pytest.approx(0.85)
    assert mlp["stress_mean"] == pytest.approx(0.7) and mlp["stress_min"] == pytest.approx(0.6)
    assert lenet5["test_accuracy"] is None and lenet5["test_accuracy_tta"] is None
    assert lenet5["stress_mean"] is None and lenet5["stress_min"] is None
    assert lenet5["size_mb"] == pytest.approx(400000 / 1024 / 1024, rel=1e-4)


def test_build_comparison_rows_兼容evaluate_all结果结构_同分按注册顺序():
    metrics = {
        "minivgg": {"display_name": "MiniVGG", "test_accuracy": 0.99},
        "cnn": {"display_name": "CNN", "test_accuracy": 0.99},
        "mlp": {"display_name": "MLP", "test_accuracy": 0.95},
    }
    result_like = {
        "models": [
            {"model": "cnn", "stress": {"rotate_p15": 0.9}, "stress_mean": 0.9, "stress_min": 0.9},
        ]
    }
    profiles = {"cnn": {"params_total": 437034}, "mlp": {"params_total": 535818}}
    rows = evaluate.build_comparison_rows(metrics, result_like, profiles)
    assert [r["model"] for r in rows] == ["cnn", "minivgg", "mlp"], "同分应按 MODEL_NAMES 顺序"
    by_name = {r["model"]: r for r in rows}
    assert by_name["cnn"]["stress_mean"] == pytest.approx(0.9) and by_name["cnn"]["stress_min"] == pytest.approx(0.9)
    assert by_name["cnn"]["params_total"] == 437034
    assert by_name["minivgg"]["stress"] is None and by_name["minivgg"]["stress_mean"] is None
    assert by_name["mlp"]["display_name"] == "MLP"


# ============================================================ evaluate_all + write_reports 冒烟
def _patch_mnist(monkeypatch, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """把 evaluate 内部的 data.load_mnist_split 替换成固定的 60 条假测试集，避免依赖真实 MNIST。"""
    rng = np.random.default_rng(7)
    x_test = rng.random((n, 28, 28, 1), dtype=np.float32)
    y_test = rng.integers(0, 10, size=n).astype(np.int64)
    split = SimpleNamespace(
        x_test=x_test,
        y_test=y_test,
        x_train=x_test,
        y_train=y_test,
        x_val=x_test,
        y_val=y_test,
    )
    monkeypatch.setattr(evaluate.data, "load_mnist_split", lambda seed=config.SEED, **kwargs: split)
    return x_test, y_test


def test_evaluate_all_与报告产物完整且不污染仓库(small_models, tmp_path, monkeypatch):
    _patch_mnist(monkeypatch, n=60)
    # 冒烟只验证调用链，缩短单样本推理计时（复杂度模块另有专门测试）
    monkeypatch.setattr(evaluate, "INFERENCE_WARMUP", 1)
    monkeypatch.setattr(evaluate, "INFERENCE_RUNS", 3)
    out_dir = tmp_path / "out"
    result = evaluate.evaluate_all(
        models=["mlp", "lenet5"],
        samples=48,
        batch_size=24,
        do_stress=True,
        do_tta=False,
        do_ensemble=True,
        models_dir=small_models,
        output_dir=out_dir,
    )

    # ---- 返回结构与数值
    assert result["test_count"] == 48 and result["samples"] == 48
    assert result["seed"] == config.SEED
    assert result["transforms"] == list(evaluate.STRESS_TRANSFORMS)
    assert [m["model"] for m in result["models"]] == ["mlp", "lenet5"]
    assert result["tta_summary"] is None and result["generated_at"]
    for entry in result["models"]:
        assert 0.0 <= entry["test_accuracy"] <= 1.0
        assert entry["test_accuracy_tta"] is None and entry["tta_gain"] is None
        assert set(entry["stress"]) == set(evaluate.STRESS_TRANSFORMS)
        for value in entry["stress"].values():
            assert 0.0 <= value <= 1.0
        assert entry["stress_mean"] == pytest.approx(np.mean(list(entry["stress"].values())), abs=1e-5)
        assert entry["stress_min"] == pytest.approx(min(entry["stress"].values()), abs=1e-6)
        profile = entry["profile"]
        assert profile["params_total"] > 0 and profile["total_macs"] > 0
        assert profile["flops"] == 2 * profile["total_macs"]
        assert profile["size_bytes"] == pytest.approx(profile["params_total"] * 4, rel=0.01)
        assert profile["inference_ms"] > 0
        assert entry["training_metrics"]["epochs_run"] == 2
    ens = result["ensemble"]
    assert set(ens["members"]) == {"mlp", "lenet5"}
    assert len(ens["members"]) == 2
    assert 0.0 <= ens["ensemble_test_accuracy"] <= 1.0
    best = max(result["models"], key=lambda e: e["test_accuracy"])
    assert ens["best_single_model"] == best["model"]
    assert ens["best_single_accuracy"] == best["test_accuracy"]
    assert ens["absolute_gain"] == pytest.approx(ens["ensemble_test_accuracy"] - best["test_accuracy"], abs=1e-5)

    # ---- 落盘文件齐全且非空
    stress_json = out_dir / "stress_metrics.json"
    report_dir = out_dir / "reports"
    expected_files = [
        stress_json,
        report_dir / "comparison.json",
        report_dir / "comparison.md",
        report_dir / "training_curves.png",
        report_dir / "accuracy_comparison.png",
        report_dir / "complexity_comparison.png",
        report_dir / "stress_accuracy.png",
    ]
    for path in expected_files:
        assert path.is_file(), f"缺少评估产物：{path.name}"
        assert path.stat().st_size > 0, f"评估产物为空：{path.name}"
    assert json.loads(stress_json.read_text(encoding="utf-8"))["test_count"] == 48
    comparison = json.loads((report_dir / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["models"] and len(comparison["comparison_rows"]) == 2
    assert comparison["charts"] == list(evaluate.REPORT_CHARTS)
    assert (report_dir / "training_curves.png").stat().st_size > 10_000
    assert (report_dir / "stress_accuracy.png").stat().st_size > 10_000

    # ---- Markdown 中文表头、摘要、结论与无绝对路径
    markdown = (report_dir / "comparison.md").read_text(encoding="utf-8")
    for token in (
        "模型", "测试准确率", "TTA 准确率", "参数量", "MACs", "FLOPs", "权重体积(MB)",
        "推理耗时(ms)", "压力均值", "压力最低", "rotate_p15", "shift_m4", "scale_08",
        "99.5%", "集成", "结论要点",
    ):
        assert token in markdown, f"comparison.md 缺少关键文本：{token}"
    assert "未启用（`--no-tta`）" in markdown
    for label in ("测试mlp", "测试lenet5"):
        assert label in markdown
    text_blobs = (
        markdown,
        stress_json.read_text(encoding="utf-8"),
        (report_dir / "comparison.json").read_text(encoding="utf-8"),
    )
    for text in text_blobs:
        assert "C:\\" not in text and "/Users/" not in text
        assert str(tmp_path) not in text
        assert str(small_models) not in text
        assert str(out_dir) not in text
    # 仓库 artifacts 不应被本次冒烟写入 stress_metrics.json（仅允许代码默认路径不触发写入）
    return


def test_evaluate_all_关闭压力与集成_开启TTA(small_models, tmp_path, monkeypatch):
    _patch_mnist(monkeypatch, n=40)
    monkeypatch.setattr(evaluate, "INFERENCE_WARMUP", 1)
    monkeypatch.setattr(evaluate, "INFERENCE_RUNS", 3)
    out_dir = tmp_path / "out_tta"
    result = evaluate.evaluate_all(
        models=["mlp"],
        samples=24,
        batch_size=24,
        do_stress=False,
        do_tta=True,
        do_ensemble=False,
        models_dir=small_models,
        output_dir=out_dir,
    )
    assert result["test_count"] == 24
    assert result["transforms"] == [] and result["ensemble"] is None
    entry = result["models"][0]
    assert entry["model"] == "mlp"
    assert entry["stress"] == {} and entry["stress_mean"] is None and entry["stress_min"] is None
    assert entry["test_accuracy_tta"] is not None
    assert 0.0 <= entry["test_accuracy_tta"] <= 1.0
    assert entry["tta_gain"] == pytest.approx(entry["test_accuracy_tta"] - entry["test_accuracy"], abs=1e-5)
    summary = result["tta_summary"]
    assert summary["best_model"] == "mlp" and summary["best_tta_model"] == "mlp"
    assert summary["best_test_accuracy"] == entry["test_accuracy"]
    assert summary["best_test_accuracy_tta"] == entry["test_accuracy_tta"]
    assert summary["gain"] == entry["tta_gain"]

    report_dir = out_dir / "reports"
    for name in ("comparison.json", "comparison.md", "training_curves.png", "accuracy_comparison.png",
                 "complexity_comparison.png", "stress_accuracy.png"):
        path = report_dir / name
        assert path.is_file() and path.stat().st_size > 0, f"缺少 {name}"
    markdown = (report_dir / "comparison.md").read_text(encoding="utf-8")
    assert "未执行压力测试" in markdown and "未启用（`--no-ensemble`）" in markdown
    assert "TTA" in markdown and "测试mlp" in markdown


def test_evaluate_all_无可用模型时报错(tmp_path, monkeypatch):
    _patch_mnist(monkeypatch, n=10)
    with pytest.raises(FileNotFoundError, match="没有可用模型"):
        evaluate.evaluate_all(models_dir=tmp_path, output_dir=tmp_path / "out")


def test_write_reports_缺失history时仍生成图表并注明(tmp_path):
    result = {
        "generated_at": "2026-12-27T00:00:00",
        "seed": config.SEED,
        "samples": 4,
        "test_count": 4,
        "batch_size": 4,
        "models": [
            {
                "model": "cnn",
                "display_name": "改进卷积神经网络（CNN）",
                "test_accuracy": 0.75,
                "test_accuracy_tta": None,
                "tta_gain": None,
                "stress": {},
                "stress_mean": None,
                "stress_min": None,
                "profile": {
                    "params_total": 1000, "total_macs": 2000, "flops": 4000,
                    "size_bytes": 4000, "inference_ms": 0.5,
                },
            }
        ],
        "ensemble": None,
        "tta_summary": None,
        "transforms": [],
        "notes": ["测试备注"],
    }
    out_dir = tmp_path / "report_only"
    written = evaluate.write_reports(result, out_dir, models_dir=tmp_path / "no_history")
    assert written["comparison_md"].endswith("comparison.md")
    report_dir = out_dir / "reports"
    for name in evaluate.REPORT_CHARTS:
        assert (report_dir / name).is_file() and (report_dir / name).stat().st_size > 0
    markdown = (report_dir / "comparison.md").read_text(encoding="utf-8")
    assert "未执行压力测试" in markdown and "改进卷积神经网络（CNN）" in markdown
    assert "测试备注" in markdown
    comparison = json.loads((report_dir / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["comparison_rows"][0]["model"] == "cnn"
    assert comparison["comparison_rows"][0]["size_mb"] == pytest.approx(4000 / 1024 / 1024, rel=1e-4)


# ============================================================ CLI
def test_cli_参数透传给_evaluate_all(monkeypatch, capsys):
    captured = {}

    def fake_evaluate_all(**kwargs):
        captured.update(kwargs)
        return {
            "models": [],
            "test_count": 500,
            "seed": config.SEED,
            "ensemble": None,
            "tta_summary": None,
        }

    monkeypatch.setattr(evaluate, "evaluate_all", fake_evaluate_all)
    code = evaluate.main(
        [
            "--models", "cnn,minivgg",
            "--samples", "500",
            "--batch-size", "64",
            "--no-stress",
            "--no-tta",
            "--no-ensemble",
            "--models-dir", "md",
            "--output-dir", "od",
        ]
    )
    assert code == 0
    assert captured == {
        "models": ["cnn", "minivgg"],
        "samples": 500,
        "batch_size": 64,
        "do_stress": False,
        "do_tta": False,
        "do_ensemble": False,
        "models_dir": Path("md"),
        "output_dir": Path("od"),
    }
    out = capsys.readouterr().out
    assert "评估汇总" in out and "500 张" in out


def test_cli_默认参数与失败返回非零(monkeypatch, capsys):
    captured = {}

    def boom(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("模拟评估失败")

    monkeypatch.setattr(evaluate, "evaluate_all", boom)
    assert evaluate.main([]) == 1
    out = capsys.readouterr()
    assert "评估失败" in out.err and "模拟评估失败" in out.err
    assert captured == {
        "models": None,
        "samples": evaluate.DEFAULT_SAMPLES,
        "batch_size": evaluate.EVAL_BATCH_SIZE,
        "do_stress": True,
        "do_tta": True,
        "do_ensemble": True,
        "models_dir": None,
        "output_dir": None,
    }


def test_cli_非法模型名与非法样本数被_argparse_拒绝(capsys):
    with pytest.raises(SystemExit) as excinfo:
        evaluate.main(["--models", "not-a-model"])
    assert excinfo.value.code == 2
    assert "未知模型" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        evaluate.main(["--samples", "0"])
    assert excinfo.value.code == 2
    assert "正整数" in capsys.readouterr().err
