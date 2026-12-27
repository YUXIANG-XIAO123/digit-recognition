"""GUI 纯逻辑层测试（不创建 Tk 窗口、不加载 TensorFlow）：helpers 全部函数 + GUI 源文件语法编译检查。"""
from __future__ import annotations

import math
import py_compile
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from digitrec import config, paths
from digitrec.gui import helpers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
GUI_FILES = [
    SRC_DIR / "digitrec" / "gui" / "__init__.py",
    SRC_DIR / "digitrec" / "gui" / "__main__.py",
    SRC_DIR / "digitrec" / "gui" / "helpers.py",
    SRC_DIR / "digitrec" / "gui" / "canvas.py",
    SRC_DIR / "digitrec" / "gui" / "app.py",
    PROJECT_ROOT / "scripts" / "run_gui.py",
]
FILENAME_PATTERN = re.compile(r"^\d{8}-\d{6}-\d{3}(-\d+)?\.png$")


# ============================================================ 模式标签
def test_mode_labels_mapping():
    assert helpers.MODE_LABELS == {"single": "单模型", "tta": "TTA 多视图", "ensemble": "集成 Top-3"}
    assert list(helpers.MODE_LABELS) == ["single", "tta", "ensemble"]


@pytest.mark.parametrize("mode,label", [("single", "单模型"), ("tta", "TTA 多视图"), ("ensemble", "集成 Top-3")])
def test_label_and_mode_roundtrip(mode, label):
    assert helpers.label_to_mode(label) == mode
    assert helpers.mode_to_label(mode) == label
    # 已传入模式键时 label_to_mode 原样返回，方便调用方容错
    assert helpers.label_to_mode(mode) == mode


@pytest.mark.parametrize("bad", ["", "单模型 ", "TTA", "unknown", "集成Top-3", None])
def test_label_to_mode_rejects_unknown(bad):
    with pytest.raises(ValueError):
        helpers.label_to_mode(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", "SINGLE", "top3", None])
def test_mode_to_label_rejects_unknown(bad):
    with pytest.raises(ValueError):
        helpers.mode_to_label(bad)  # type: ignore[arg-type]


# ============================================================ 格式化
def test_format_confidence_basic_and_clamp():
    assert helpers.format_confidence(0.0) == "0.00%"
    assert helpers.format_confidence(1.0) == "100.00%"
    assert helpers.format_confidence(0.9923) == "99.23%"
    assert helpers.format_confidence(0.5) == "50.00%"
    # 限幅到 [0, 1]
    assert helpers.format_confidence(1.7) == "100.00%"
    assert helpers.format_confidence(-0.2) == "0.00%"
    # 非有限值按 0 处理
    assert helpers.format_confidence(float("nan")) == "0.00%"
    assert helpers.format_confidence(float("inf")) == "0.00%"
    assert helpers.format_confidence(float("-inf")) == "0.00%"


def test_format_model_option():
    assert helpers.format_model_option("cnn", 0.994) == "cnn · 99.4%"
    assert helpers.format_model_option("miniresnet", 0.9955) == "miniresnet · 99.6%"
    assert helpers.format_model_option("minivgg", 1.0) == "minivgg · 100.0%"
    assert helpers.format_model_option("mlp", 0.0) == "mlp · 0.0%"
    assert helpers.format_model_option("mlp", None) == "mlp"  # 无 metrics 只显示名称
    assert helpers.format_model_option("mlp", float("nan")) == "mlp"


def test_pick_default_model():
    assert helpers.pick_default_model(["mlp", "cnn"], "cnn") == "cnn"
    assert helpers.pick_default_model(["mlp", "cnn"], "miniresnet") == "mlp"  # 首选不在则取第一个
    assert helpers.pick_default_model(["mlp"], config.DEFAULT_MODEL) == "mlp"
    assert helpers.pick_default_model([], "cnn") == ""
    assert helpers.pick_default_model(("lenet5", "mlp"), "cnn") == "lenet5"


def test_format_history_entry():
    entry = helpers.format_history_entry(1, 7, 0.9923, "single", "cnn")
    assert entry == "#1 数字 7 · 99.23% · 单模型 · cnn"
    # mode 传模式键也能正确转成中文标签；不传模型名时不带模型后缀
    assert helpers.format_history_entry(2, 3, 0.5, "tta") == "#2 数字 3 · 50.00% · TTA 多视图"
    assert helpers.format_history_entry(3, 0, 1.0, "ensemble", "ensemble(cnn+minivgg+mlp)") == (
        "#3 数字 0 · 100.00% · 集成 Top-3 · ensemble(cnn+minivg…"
    )
    # 超长模型名被截断，保证行文不过长
    long_entry = helpers.format_history_entry(4, 1, 0.25, "ensemble", "x" * 50)
    assert "…" in long_entry and "x" * 30 not in long_entry


def test_summarize_prediction_normal_and_empty():
    ok = SimpleNamespace(
        model_name="cnn", mode="single", digit=7, confidence=0.9923, elapsed_ms=12.34, is_empty=False
    )
    text = helpers.summarize_prediction(ok)
    assert text == "数字 7 · 置信度 99.23% · 耗时 12.3 ms · 模型 cnn · 模式 单模型"

    tta = SimpleNamespace(
        model_name="mlp", mode="tta", digit=3, confidence=0.5, elapsed_ms=40.0, is_empty=False
    )
    assert helpers.summarize_prediction(tta) == "数字 3 · 置信度 50.00% · 耗时 40.0 ms · 模型 mlp · 模式 TTA 多视图"

    empty = SimpleNamespace(
        model_name="cnn", mode="ensemble", digit=-1, confidence=0.0, elapsed_ms=0.42, is_empty=True
    )
    empty_text = helpers.summarize_prediction(empty)
    assert "未检测到数字" in empty_text and "模型 cnn" in empty_text and "模式 集成 Top-3" in empty_text
    assert "耗时 0.4 ms" in empty_text


def test_describe_error():
    assert helpers.describe_error(ValueError("模型\n缺失   了")) == "模型 缺失 了"
    assert helpers.describe_error(RuntimeError("")) == "RuntimeError"
    long_message = helpers.describe_error(RuntimeError("错" * 600))
    assert len(long_message) <= 400 and long_message.endswith("…")


def test_trim_history_limit_and_order():
    items = [f"#{i}" for i in range(1, 11)]  # 最新在前
    assert helpers.trim_history(items, 8) == [f"#{i}" for i in range(1, 9)]
    assert helpers.trim_history(items, 3) == ["#1", "#2", "#3"]
    assert helpers.trim_history(items) == [f"#{i}" for i in range(1, 9)]  # 默认 limit=8
    assert helpers.trim_history(["a", "b"], 8) == ["a", "b"]
    assert helpers.trim_history(["a", "b"], 0) == []
    assert helpers.trim_history([], 8) == []
    original = ["a", "b", "c"]
    result = helpers.trim_history(original, 2)
    assert result == ["a", "b"] and original == ["a", "b", "c"]  # 不修改入参


# ============================================================ 用户样本保存
def _diag_image(scale: float) -> np.ndarray:
    """28×28 对角亮点图：scale=1 时值域 {0,1}，scale=255 时值域 {0,255}。"""
    return np.eye(28, dtype=np.float32) * np.float32(scale)


def _assert_saved_png(path: Path, expected_dir: Path, expected_pixels: np.ndarray) -> None:
    assert path.is_file()
    assert path.parent == expected_dir
    assert FILENAME_PATTERN.match(path.name), path.name
    with Image.open(path) as img:
        assert img.mode == "L"
        assert img.size == (28, 28)
        arr = np.asarray(img)
    assert arr.dtype == np.uint8
    assert np.array_equal(arr, expected_pixels)


def test_save_user_sample_float_01(tmp_path):
    saved = helpers.save_user_sample(_diag_image(1.0).astype(np.float32), 3, base_dir=tmp_path)
    assert saved.suffix == ".png"
    assert saved.parent.name == "3"
    assert saved.parent.parent == tmp_path
    expected = np.eye(28, dtype=np.uint8) * 255
    _assert_saved_png(saved, tmp_path / "3", expected)


def test_save_user_sample_uint8_0255_matches_float(tmp_path):
    pixels = _diag_image(255.0).astype(np.uint8)
    saved_u8 = helpers.save_user_sample(pixels, 3, base_dir=tmp_path / "u8")
    saved_f = helpers.save_user_sample(_diag_image(1.0).astype(np.float32), 3, base_dir=tmp_path / "f")
    _assert_saved_png(saved_u8, tmp_path / "u8" / "3", pixels)
    _assert_saved_png(saved_f, tmp_path / "f" / "3", pixels)
    # 两种值域输入得到完全一致的像素
    with Image.open(saved_u8) as a, Image.open(saved_f) as b:
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_save_user_sample_accepts_28x28x1_and_rounds(tmp_path):
    arr = np.zeros((28, 28, 1), dtype=np.float32)
    arr[5, 6, 0] = 0.5  # 0.5 * 255 = 127.5 → 四舍五入 128
    arr[7, 8, 0] = 1.0
    saved = helpers.save_user_sample(arr, 7, base_dir=tmp_path)
    expected = np.zeros((28, 28), dtype=np.uint8)
    expected[5, 6] = 128
    expected[7, 8] = 255
    _assert_saved_png(saved, tmp_path / "7", expected)


def test_save_user_sample_consecutive_names_differ(tmp_path):
    first = helpers.save_user_sample(_diag_image(1.0), 5, base_dir=tmp_path)
    second = helpers.save_user_sample(_diag_image(1.0), 5, base_dir=tmp_path)
    third = helpers.save_user_sample(_diag_image(1.0), 5, base_dir=tmp_path)
    assert len({first, second, third}) == 3
    for p in (first, second, third):
        assert p.is_file() and p.parent == tmp_path / "5"
        assert FILENAME_PATTERN.match(p.name)


def test_save_user_sample_creates_nested_dirs(tmp_path):
    base = tmp_path / "a" / "b" / "user_samples"
    saved = helpers.save_user_sample(_diag_image(1.0), 0, base_dir=base)
    assert saved.parent == base / "0"
    assert saved.is_file()


@pytest.mark.parametrize("bad_label", [-1, 10, 1.5, "3", True, None])
def test_save_user_sample_rejects_bad_label(tmp_path, bad_label):
    with pytest.raises(ValueError):
        helpers.save_user_sample(_diag_image(1.0), bad_label, base_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []  # 校验失败不落任何文件


@pytest.mark.parametrize(
    "shape",
    [(27, 28), (28, 27), (28, 28, 3), (28, 28, 1, 1), (784,), (56, 56)],
)
def test_save_user_sample_rejects_bad_shape(tmp_path, shape):
    with pytest.raises(ValueError, match="28×28"):
        helpers.save_user_sample(np.zeros(shape, dtype=np.uint8), 2, base_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_save_user_sample_rejects_out_of_range(tmp_path):
    negative = np.zeros((28, 28), dtype=np.float32)
    negative[0, 0] = -0.1
    with pytest.raises(ValueError):
        helpers.save_user_sample(negative, 4, base_dir=tmp_path)
    too_big = np.full((28, 28), 300, dtype=np.float32)
    with pytest.raises(ValueError):
        helpers.save_user_sample(too_big, 4, base_dir=tmp_path)
    nan_img = np.full((28, 28), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        helpers.save_user_sample(nan_img, 4, base_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_save_user_sample_default_base_is_user_samples_dir(monkeypatch, tmp_path):
    """不传 base_dir 时默认写入 paths.USER_SAMPLES_DIR（测试中替换为临时目录，不动真实 data/）。"""
    monkeypatch.setattr(paths, "USER_SAMPLES_DIR", tmp_path / "user_samples")
    saved = helpers.save_user_sample(_diag_image(1.0), 9)
    assert saved.parent == tmp_path / "user_samples" / "9"
    assert saved.is_file()


def test_relative_display_path_hides_absolute_and_drive():
    inside = paths.PROJECT_ROOT / "data" / "user_samples" / "7" / "20261227-120000-001.png"
    shown = helpers.relative_display_path(inside)
    assert shown == "data/user_samples/7/20261227-120000-001.png"
    assert ":" not in shown and "\\" not in shown
    outside = Path("C:/some/where/else/sample.png")
    assert helpers.relative_display_path(outside) == "sample.png"


# ============================================================ 预处理步骤展示
def test_short_step_name():
    cases = {
        "1. 灰度输入": "灰度输入",
        "2. 自动极性：检测到白底黑字，保持不变": "自动极性",
        "3. 前景掩码（Otsu 阈值 + 去除孤立噪点）": "前景掩码",
        "4. 外接框裁剪（40×200 像素）": "外接框裁剪",
        "5. 等比缩放（最长边 20 像素 → 12×20）": "等比缩放",
        "6. 嵌入 28×28 黑色画布（外接框居中）": "嵌入 28…",
        "7. 按前景质心居中（平移 dx=0, dy=0）": "按前景质心…",
        "8. 最终 28×28 输入（8 倍放大预览，黑底白字）": "最终 28…",
        "空图：输入尺寸为 0，输出全零 28×28": "空图",
        "": "",
    }
    for raw, expected in cases.items():
        got = helpers.short_step_name(raw)
        assert got == expected, (raw, got)
        assert len(got) <= 6
    assert helpers.short_step_name("3. 前景掩码（Otsu 阈值 + 去除孤立噪点）", max_len=3) == "前景…"


def test_pick_steps():
    steps = [(f"{i}. 步骤", np.zeros((4, 4), dtype=np.uint8)) for i in range(1, 10)]  # 9 步
    picked = helpers.pick_steps(steps, limit=6)
    assert len(picked) == 6
    assert picked[0] == steps[0] and picked[-1] == steps[-1]  # 恒含首尾（原图与最终 28×28）
    names = [name for name, _ in picked]
    assert names == [f"{i}. 步骤" for i in (1, 3, 4, 6, 7, 9)]
    assert len({id(item[1]) for item in picked}) == 6  # 等间隔、不重复

    few = steps[:4]
    assert helpers.pick_steps(few, limit=6) == few  # 少于上限时全取
    assert helpers.pick_steps(few, limit=6) is not few  # 返回新列表
    assert helpers.pick_steps(steps, limit=2) == [steps[0], steps[-1]]
    assert helpers.pick_steps(steps, limit=1) == [steps[-1]]
    assert helpers.pick_steps(steps, limit=0) == []
    assert helpers.pick_steps([], limit=6) == []


def test_render_step_thumbnail_upscale_uses_nearest():
    arr = np.eye(28, dtype=np.uint8) * 255  # 只有纯黑 / 纯白
    thumb = helpers.render_step_thumbnail(arr, size=64)
    assert isinstance(thumb, Image.Image)
    assert thumb.mode == "L" and thumb.size == (64, 64)
    pixels = np.asarray(thumb)
    # 最近邻放大不会产生中间灰度
    assert set(np.unique(pixels).tolist()) <= {0, 255}
    assert int(pixels.max()) == 255

    # 0..1 浮点输入与 uint8 输入结果一致
    thumb_float = helpers.render_step_thumbnail(arr.astype(np.float32) / 255.0, size=64)
    assert np.array_equal(np.asarray(thumb_float), pixels)


def test_render_step_thumbnail_downscale_uses_lanczos():
    arr = np.zeros((224, 224), dtype=np.uint8)
    arr[40:180, 40:180] = 255  # 中间亮块，缩小后边缘出现抗锯齿过渡
    thumb = helpers.render_step_thumbnail(arr, size=64)
    assert thumb.size == (64, 64) and thumb.mode == "L"
    pixels = np.asarray(thumb)
    assert 0 < len(np.unique(pixels)) and int(pixels.max()) == 255
    # LANCZOS 缩小：边缘存在中间灰度（最近邻不会有）
    assert np.any((pixels > 0) & (pixels < 255))


def test_render_step_thumbnail_nonsquare_and_empty():
    # 非正方形裁剪步骤（40×200 纵向长条）：等比缩到 13×64 后居中贴在暗底 64×64 上
    arr = np.zeros((40, 200), dtype=np.uint8)
    arr[:, 80:120] = 255
    thumb = helpers.render_step_thumbnail(arr, size=64)
    assert thumb.size == (64, 64) and thumb.mode == "L"
    pixels = np.asarray(thumb)
    assert pixels[32, 32] == 255 and pixels[2, 2] == 0  # 居中亮块、两侧暗底
    # 空数组防御：返回全黑缩略图
    empty = helpers.render_step_thumbnail(np.zeros((0, 0), dtype=np.uint8), size=64)
    assert empty.size == (64, 64) and int(np.asarray(empty).max()) == 0


# ============================================================ 源文件语法与编码
@pytest.mark.parametrize("path", GUI_FILES, ids=lambda p: p.name)
def test_gui_sources_compile(path: Path):
    assert path.is_file(), f"缺少源文件：{path}"
    source = path.read_text(encoding="utf-8")  # UTF-8 可解码
    assert source.strip(), "源文件为空"
    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as exc:
        pytest.fail(f"{path.name} 语法编译失败：{exc}")


def test_helpers_does_not_import_tkinter_or_tensorflow():
    """helpers 应为纯函数层：源码不导入 tkinter / tensorflow（不污染模块状态）。"""
    source = (SRC_DIR / "digitrec" / "gui" / "helpers.py").read_text(encoding="utf-8")
    code_lines = [line for line in source.splitlines() if not line.lstrip().startswith("#")]
    body = "\n".join(code_lines)
    for banned in ("import tkinter", "from tkinter", "tensorflow", "keras"):
        assert banned not in body, f"helpers.py 不应出现 {banned!r}"


def test_gui_package_init_is_lazy():
    """gui/__init__.py 导出 run 且不顶层导入 app（避免导入 helpers 时加载 TensorFlow / Tk）。"""
    source = (SRC_DIR / "digitrec" / "gui" / "__init__.py").read_text(encoding="utf-8")
    assert "def run(" in source
    assert "\nfrom .app import" not in source  # 仅允许在函数体内延迟导入
    assert "from .app import run as _run" in source


def test_canvas_and_app_have_required_api():
    """静态检查：canvas.py 定义 DigitCanvas 且提供约定方法；app.py 定义 App 与 run。"""
    canvas_src = (SRC_DIR / "digitrec" / "gui" / "canvas.py").read_text(encoding="utf-8")
    for name in ("class DigitCanvas(ttk.Frame)", "def get_image", "def set_image", "def clear", "def has_content",
                 "def set_brush", "def undo", "def redo", "save_sample_callback"):
        assert name in canvas_src, name
    app_src = (SRC_DIR / "digitrec" / "gui" / "app.py").read_text(encoding="utf-8")
    for name in ("class App(", "def run()", "SetProcessDpiAwareness", "threading.Thread", "queue.Queue",
                 "askinteger", "askopenfilename", "after("):
        assert name in app_src, name
    run_gui = (PROJECT_ROOT / "scripts" / "run_gui.py").read_text(encoding="utf-8")
    assert "digitrec.gui" in run_gui and "run()" in run_gui


def test_math_helpers_sanity():
    """与上面用例互补的小断言：ensure NaN 判断与舍入文本稳定。"""
    assert not math.isnan(float(helpers.format_confidence(0.12345).rstrip("%")))
