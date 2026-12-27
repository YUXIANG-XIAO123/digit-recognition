"""预处理模块单元测试：全部使用合成图像，不依赖 MNIST 文件，也不导入 TensorFlow。

约定：最终输出为“黑底白字”——数字笔画接近 1（亮），背景为 0（暗）。
"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from digitrec import preprocess as pp

CANVAS_CENTER = 14.0


# ============================================================ 合成图像与断言工具
def _draw_one(
    size: int = 280,
    bg: int = 255,
    fg: int = 0,
    height: int = 200,
    bar: int = 40,
    base: int = 30,
    x: int | None = None,
    y: int | None = None,
) -> Image.Image:
    """在 ``size×size`` 画布上画一个“1”形数字：粗竖笔 + 底座（可指定位置/颜色/大小）。"""
    img = Image.new("L", (size, size), bg)
    draw = ImageDraw.Draw(img)
    if x is None:
        x = (size - bar) // 2
    if y is None:
        y = (size - height) // 2
    draw.rectangle([x, y, x + bar - 1, y + height - 1], fill=fg)  # 竖笔
    draw.rectangle([x - base, y + height - bar // 2, x + bar - 1 + base, y + height - 1], fill=fg)  # 底座
    return img


def _centroid(out: np.ndarray) -> tuple[float, float]:
    """按亮度加权计算 28×28 输出的质心 (x, y)。"""
    w = out.astype(np.float64)
    total = float(w.sum())
    assert total > 0, "输出全黑，无法计算质心"
    yy, xx = np.mgrid[0 : out.shape[0], 0 : out.shape[1]]
    return float((w * xx).sum() / total), float((w * yy).sum() / total)


def _extent(out: np.ndarray, thr: float = 0.3) -> tuple[int, int]:
    """返回输出中亮度超过 thr 的像素包围盒尺寸 (高, 宽)。"""
    rows = np.flatnonzero(out.max(axis=1) > thr)
    cols = np.flatnonzero(out.max(axis=0) > thr)
    assert rows.size > 0 and cols.size > 0, f"输出中没有亮度超过 {thr} 的笔画像素"
    return int(rows[-1] - rows[0] + 1), int(cols[-1] - cols[0] + 1)


def _assert_centered(out: np.ndarray, tol: float = 2.0) -> None:
    """断言输出质心位于画布中心 (14, 14) 附近 ±tol 像素内。"""
    cx, cy = _centroid(out)
    assert abs(cx - CANVAS_CENTER) <= tol and abs(cy - CANVAS_CENTER) <= tol, (
        f"质心应位于 ({CANVAS_CENTER}, {CANVAS_CENTER}) 附近 ±{tol}px，实际为 ({cx:.2f}, {cy:.2f})"
    )


# ============================================================ 基本方向：白底黑字 / 黑底白字
def test_白底黑字粗笔画_输出为黑底白字且居中():
    out = pp.preprocess_image(_draw_one())

    assert isinstance(out, np.ndarray)
    assert out.shape == (28, 28), f"输出形状应为 (28, 28)，实际 {out.shape}"
    assert out.dtype == np.float32, f"输出 dtype 应为 float32，实际 {out.dtype}"
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0, "输出值域应在 [0, 1]"
    assert float(out.max()) > 0.9, "数字笔画峰值应接近 1（白色）"

    # 方向检查：黑底白字 → 中心亮（笔画），四角与画布边缘暗（背景 0）
    assert float(out[14, 14]) > 0.8, "画布中心应为高亮笔画"
    for name, value in (("左上", out[0, 0]), ("右上", out[0, -1]), ("左下", out[-1, 0]), ("右下", out[-1, -1])):
        assert float(value) < 0.05, f"{name}角应为黑色背景，实际亮度 {value:.3f}"
    border = np.concatenate([out[0], out[-1], out[:, 0], out[:, -1]])
    assert float(border.mean()) < 0.05, f"画布边缘应为黑色背景，实际平均亮度 {border.mean():.3f}"
    assert float(np.median(out)) == 0.0, "大部分像素应为背景 0（黑底）"

    # 笔画亮、背景暗：高亮像素只占少数，且高亮像素本身很亮
    bright = out[out > 0.3]
    assert 40 <= bright.size, f"笔画像素过少（{bright.size}），数字可能过细或丢失"
    assert bright.size / out.size < 0.35, "前景占比过高，背景可能未清零"
    assert float(bright.mean()) > 0.8, f"笔画区域平均亮度应显著偏高，实际 {bright.mean():.3f}"

    # 居中与尺寸
    _assert_centered(out)
    height, width = _extent(out)
    assert 18 <= height <= 22, f"数字最长边应约 20 像素，实际高 {height}"
    assert 1 <= width <= 14, f"窄数字宽度异常：{width}"


def test_黑底白笔画_自动极性后与白底黑字结果一致():
    out_white = pp.preprocess_image(_draw_one(bg=255, fg=0))
    out_black = pp.preprocess_image(_draw_one(bg=0, fg=255))

    # 黑底白字同样输出为“黑底白字 28×28”（笔画亮、背景 0）
    assert float(out_black[14, 14]) > 0.8
    assert float(out_black[0, 0]) < 0.05
    assert np.array_equal(out_black, out_white), "黑底白字应自动反色，得到与白底黑字完全一致的结果"

    # 步骤名可看出极性决策：白底保持、黑底反色
    res_white = pp.preprocess_detailed(_draw_one(bg=255, fg=0))
    res_black = pp.preprocess_detailed(_draw_one(bg=0, fg=255))
    assert "保持" in res_white.steps[1][0], f"白底黑字应保持不反色：{res_white.steps[1][0]}"
    assert "反色" in res_black.steps[1][0], f"黑底白字应反色：{res_black.steps[1][0]}"
    # 中间表示统一为“白底黑字”（边缘亮、笔画暗）
    assert float(res_black.steps[1][1][0, 0]) > 200
    assert float(res_black.steps[1][1][130, 130]) < 60


# ============================================================ 位置与尺度不变性
def test_偏到角落的数字被居中():
    # 400×400 画布，数字画在右下角
    img = _draw_one(size=400, height=80, bar=12, base=10, x=300, y=290)
    out = pp.preprocess_image(img)
    assert float(out.max()) > 0.9
    assert int((out > 0.3).sum()) >= 40, "缩放后笔画像素过少"
    _assert_centered(out)
    height, width = _extent(out)
    assert 18 <= height <= 22, f"最长边应约 20 像素，实际 {height}"


def test_很小的数字被等比放大到最长边约20像素():
    # 400×400 画布左上角一个仅 40 像素高的小数字（外接框 18×40）
    img = _draw_one(size=400, height=40, bar=6, base=6, x=20, y=15)
    res = pp.preprocess_detailed(img)
    out = res.image

    assert res.is_empty is False
    assert float(out.max()) > 0.9
    _assert_centered(out)
    height, width = _extent(out)
    assert 18 <= height <= 22, f"小数字应被放大到最长边约 20 像素，实际高 {height}"
    assert 6 <= width <= 13, f"小数字等比放大后的宽度异常：{width}"

    # 通过步骤预览直接验证：裁剪框 18×40 → 等比缩放为 9×20（宽高比保持）
    crop_preview = res.steps[3][1]
    scale_preview = res.steps[4][1]
    assert crop_preview.shape == (40, 18), f"外接框裁剪预览形状应为 (40, 18)，实际 {crop_preview.shape}"
    assert scale_preview.shape == (20, 9), f"缩放预览形状应为 (20, 9)，实际 {scale_preview.shape}"
    assert max(scale_preview.shape) == 20, "缩放后最长边应恰为 20 像素"
    assert "最长边 20" in res.steps[4][0]


def test_一像素细笔画不被当作噪点清除():
    # 100×100 画布上用 1 像素宽的线画“1”
    img = Image.new("L", (100, 100), 255)
    draw = ImageDraw.Draw(img)
    draw.line([(50, 10), (50, 90)], fill=0, width=1)  # 竖笔
    draw.line([(30, 90), (70, 90)], fill=0, width=1)  # 底座

    res = pp.preprocess_detailed(img)
    assert res.is_empty is False, "1 像素细笔画不应被当作噪点全部清除"
    out = res.image
    assert float(out.max()) > 0.9, "细笔画缩放后峰值应被拉回接近 1"
    _assert_centered(out, tol=2.0)
    height, width = _extent(out)
    assert 18 <= height <= 22, f"细笔画数字最长边应约 20 像素，实际 {height}"
    assert 5 <= width <= 14, f"细笔画数字宽度异常：{width}"


def test_深灰笔画自动对比度归一化():
    # 白底 + 深灰（90）笔画：不是纯黑，但仍应被识别并把笔画峰值拉到接近 1
    img = _draw_one(size=300, height=180, bar=34, base=24, fg=90)
    out = pp.preprocess_image(img)
    assert float(out.max()) > 0.9, "深灰笔画应做对比度归一化，峰值接近 1"
    assert int((out > 0.5).sum()) >= 40, "深灰数字的笔画像素过少"
    _assert_centered(out)
    height, width = _extent(out)
    assert 18 <= height <= 22


# ============================================================ 空白图与噪点
def test_空白图返回全零并标记为空():
    for color in (255, 0, 128, 30):
        img = Image.new("L", (120, 90), color)
        res = pp.preprocess_detailed(img)
        assert res.is_empty is True, f"纯色图（灰度 {color}）应判定为空图"
        assert res.image.shape == (28, 28) and res.image.dtype == np.float32
        assert np.array_equal(res.image, np.zeros((28, 28), dtype=np.float32)), "空图应输出全零 28×28"
        assert len(res.steps) >= 3, "空图也应保留已执行步骤的预览"

        out = pp.preprocess_image(img)
        assert isinstance(out, np.ndarray) and np.array_equal(out, np.zeros((28, 28), dtype=np.float32))


def test_离散极小噪点图判定为空图():
    # 只有一个/两个暗像素：属于噪点而非数字
    one_px = np.full((100, 100), 255, dtype=np.uint8)
    one_px[50, 50] = 0
    assert pp.preprocess_detailed(one_px).is_empty is True

    two_px = one_px.copy()
    two_px[20, 10] = 0
    res = pp.preprocess_detailed(two_px)
    assert res.is_empty is True
    assert np.array_equal(res.image, np.zeros((28, 28), dtype=np.float32))


def test_少量随机噪点仍能定位数字():
    clean = _draw_one(size=300, height=200, bar=30, base=24)
    clean_arr = np.array(clean)
    glyph_px = int((clean_arr == 0).sum())

    # 随机撒 25 个黑色噪点
    noisy = clean_arr.copy()
    rng = np.random.default_rng(0)
    for _ in range(25):
        noisy[int(rng.integers(0, 300)), int(rng.integers(0, 300))] = 0
    assert int((noisy == 0).sum()) > glyph_px, "测试构造失败：噪点未生效"

    res = pp.preprocess_detailed(noisy)
    assert res.is_empty is False
    out = res.image
    assert float(out.max()) > 0.9
    assert int((out > 0.3).sum()) >= 60, "去噪后数字笔画应完整保留"
    _assert_centered(out, tol=2.0)
    height, width = _extent(out)
    assert 18 <= height <= 22, f"含噪点图的数字最长边应约 20 像素，实际 {height}"

    # 前景掩码步骤应把 25 个孤立噪点全部过滤：掩码像素数应与干净数字完全一致
    mask_name, mask_preview = res.steps[2]
    assert "前景掩码" in mask_name
    assert int((mask_preview > 0).sum()) == glyph_px, (
        f"孤立噪点未被完全过滤：掩码像素 {int((mask_preview > 0).sum())}，干净数字 {glyph_px}"
    )


# ============================================================ 不同输入格式
def test_彩色RGB图像正常处理():
    rgb_img = Image.new("RGB", (240, 200), (255, 255, 255))
    draw = ImageDraw.Draw(rgb_img)
    draw.rectangle([110, 30, 139, 169], fill=(30, 60, 220))  # 蓝色竖笔
    draw.rectangle([90, 120, 159, 139], fill=(30, 60, 220))  # 蓝色底座

    out_pil = pp.preprocess_image(rgb_img)
    assert out_pil.shape == (28, 28) and out_pil.dtype == np.float32
    assert float(out_pil.max()) > 0.9
    assert float(out_pil[0, 0]) < 0.05
    _assert_centered(out_pil)
    height, width = _extent(out_pil)
    assert 18 <= height <= 22

    # (H, W, 3) numpy 数组与 PIL 彩色图应得到相同结果
    out_arr = pp.preprocess_image(np.array(rgb_img))
    assert np.array_equal(out_arr, out_pil), "ndarray RGB 与 PIL RGB 的预处理结果应一致"

    # (H, W, 1) 与 (H, W) 灰度数组结果一致
    gray = np.array(_draw_one(size=240, height=160, bar=30, base=20))
    assert np.array_equal(pp.preprocess_image(gray[..., None]), pp.preprocess_image(gray))

    # 浮点 0..1 数组（如归一化后的灰度）也能处理
    gray_f = gray.astype(np.float32) / 255.0
    assert np.array_equal(pp.preprocess_image(gray_f), pp.preprocess_image(gray))


def test_RGBA透明背景图像自动处理():
    # 透明底 + 不透明深色笔画 → 透明区域视为白底
    rgba_dark = Image.new("RGBA", (240, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba_dark)
    draw.rectangle([110, 30, 139, 169], fill=(0, 0, 0, 255))
    draw.rectangle([90, 120, 159, 139], fill=(0, 0, 0, 255))
    out = pp.preprocess_image(rgba_dark)
    assert float(out.max()) > 0.9 and float(out[0, 0]) < 0.05
    _assert_centered(out)
    assert 18 <= _extent(out)[0] <= 22

    # 透明底 + 不透明白色笔画 → 透明区域填黑，自动极性反色后仍识别为数字
    rgba_white = Image.new("RGBA", (240, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba_white)
    draw.rectangle([110, 30, 139, 169], fill=(255, 255, 255, 255))
    draw.rectangle([90, 120, 159, 139], fill=(255, 255, 255, 255))
    res = pp.preprocess_detailed(rgba_white)
    assert res.is_empty is False
    assert float(res.image[14, 14]) > 0.8
    _assert_centered(res.image)

    # 全透明图 → 空图
    res_empty = pp.preprocess_detailed(Image.new("RGBA", (50, 50), (0, 0, 0, 0)))
    assert res_empty.is_empty is True
    assert np.array_equal(res_empty.image, np.zeros((28, 28), dtype=np.float32))


def test_不支持的输入类型与维度报错():
    with pytest.raises(TypeError, match="不支持"):
        pp.preprocess_image("not an image")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="不支持"):
        pp.preprocess_image(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="通道"):
        pp.preprocess_image(np.zeros((10, 10, 5), dtype=np.uint8))
    with pytest.raises(ValueError, match="维度"):
        pp.preprocess_image(np.zeros(10, dtype=np.uint8))


# ============================================================ 步骤可视化
def test_预处理步骤完整且为_uint8_预览():
    img = _draw_one(size=280)
    res = pp.preprocess_detailed(img)
    names = [name for name, _ in res.steps]

    assert len(res.steps) == 8, f"应输出 8 个步骤预览，实际 {len(res.steps)}"
    assert len(set(names)) == len(names), "步骤名称不应重复"
    for name, preview in res.steps:
        assert isinstance(name, str) and name.strip(), "步骤名称应为非空字符串"
        assert isinstance(preview, np.ndarray), f"步骤「{name}」的预览应为 numpy 数组"
        assert preview.dtype == np.uint8, f"步骤「{name}」的预览 dtype 应为 uint8，实际 {preview.dtype}"
        assert preview.ndim == 2 and preview.size > 0, f"步骤「{name}」的预览形状异常：{preview.shape}"

    # 各步骤形状：灰度/极性/掩码为原图大小，之后依次为裁剪、缩放、28×28、28×28、8 倍放大
    assert res.steps[0][1].shape == (280, 280)  # 1. 灰度输入
    assert np.array_equal(res.steps[0][1], np.array(img)), "第 1 步预览应为灰度化后的原图"
    assert res.steps[1][1].shape == (280, 280)  # 2. 自动极性（白底黑字中间表示）
    assert res.steps[2][1].shape == (280, 280)  # 3. 前景掩码
    assert res.steps[3][1].shape == (200, 100)  # 4. 外接框裁剪
    assert res.steps[4][1].shape == (20, 10)  # 5. 等比缩放
    assert res.steps[5][1].shape == (28, 28)  # 6. 嵌入 28×28 画布
    assert res.steps[6][1].shape == (28, 28)  # 7. 按质心居中
    assert res.steps[7][1].shape == (224, 224)  # 8. 最终输入的 8 倍放大预览

    # 掩码为二值预览；最终放大预览与最终 28×28 一致；居中后的画布即最终画布
    assert set(np.unique(res.steps[2][1])).issubset({0, 255}), "前景掩码预览应为二值 (0/255)"
    canvas_u8 = np.rint(res.image * 255.0).astype(np.uint8)
    assert np.array_equal(res.steps[6][1], canvas_u8)
    assert np.array_equal(res.steps[7][1][::8, ::8], canvas_u8)

    # preprocess_image(return_steps=True) 与 preprocess_detailed 等价；False 时只返回数组
    res2 = pp.preprocess_image(img, return_steps=True)
    assert isinstance(res2, pp.PreprocessResult)
    assert len(res2.steps) == 8 and np.array_equal(res2.image, res.image)
    plain = pp.preprocess_image(img, return_steps=False)
    assert isinstance(plain, np.ndarray) and np.array_equal(plain, res.image)


# ============================================================ 模型输入封装
def test_to_model_input_形状_dtype_与数值():
    img = _draw_one()
    inp = pp.to_model_input(img)
    assert inp.shape == (1, 28, 28, 1), f"模型输入形状应为 (1, 28, 28, 1)，实际 {inp.shape}"
    assert inp.dtype == np.float32
    assert np.array_equal(inp[0, :, :, 0], pp.preprocess_image(img))
    assert float(inp.min()) >= 0.0 and float(inp.max()) <= 1.0
    assert float(inp.max()) > 0.9

    # ndarray 输入（含 (H, W, 3)）同样可用
    arr_inp = pp.to_model_input(np.array(img))
    assert arr_inp.shape == (1, 28, 28, 1) and np.array_equal(arr_inp, inp)

    # 空白图 → 全零输入，形状仍正确
    blank_inp = pp.to_model_input(Image.new("L", (40, 40), 255))
    assert blank_inp.shape == (1, 28, 28, 1) and blank_inp.dtype == np.float32
    assert float(blank_inp.sum()) == 0.0


# ============================================================ TTA 多视图
def test_TTA视图数量_形状_值域与平移旋转():
    base = pp.preprocess_image(_draw_one())
    views = pp.make_tta_views(base)

    assert isinstance(views, list) and len(views) == 7, f"应有 7 个 TTA 视图（≥6），实际 {len(views)}"
    for idx, view in enumerate(views):
        assert view.shape == (28, 28), f"第 {idx} 个视图形状应为 (28, 28)，实际 {view.shape}"
        assert view.dtype == np.float32, f"第 {idx} 个视图 dtype 应为 float32，实际 {view.dtype}"
        assert float(view.min()) >= 0.0 and float(view.max()) <= 1.0, f"第 {idx} 个视图值域超出 [0, 1]"

    # 第一项必须等于原图（且是拷贝，不与输入共享内存）
    assert np.array_equal(views[0], base), "第一个 TTA 视图应等于原图"
    assert views[0] is not base and not np.shares_memory(views[0], base)

    # 上/下/左/右平移 1 像素：内容严格平移，空出的一行/列补 0（黑色）
    assert np.array_equal(views[1][:-1, :], base[1:, :]) and float(views[1][-1, :].max()) == 0.0, "上移视图不正确"
    assert np.array_equal(views[2][1:, :], base[:-1, :]) and float(views[2][0, :].max()) == 0.0, "下移视图不正确"
    assert np.array_equal(views[3][:, :-1], base[:, 1:]) and float(views[3][:, -1].max()) == 0.0, "左移视图不正确"
    assert np.array_equal(views[4][:, 1:], base[:, :-1]) and float(views[4][:, 0].max()) == 0.0, "右移视图不正确"

    # ±8° 旋转视图：与原图不同、仍保留笔画、整体位置不发生大偏移
    bx, by = _centroid(base)
    for idx, rot in enumerate(views[5:], start=5):
        assert not np.array_equal(rot, base), f"第 {idx} 个旋转视图不应与原图相同"
        assert float(rot.sum()) > 0.0, f"第 {idx} 个旋转视图不应全黑"
        rx, ry = _centroid(rot)
        assert abs(rx - bx) <= 2.5 and abs(ry - by) <= 2.5, (
            f"第 {idx} 个旋转视图质心偏移过大：({rx:.2f}, {ry:.2f}) vs 原图 ({bx:.2f}, {by:.2f})"
        )
    # 两个方向的旋转应互不相同（符号相反）
    assert not np.array_equal(views[5], views[6]), "+8° 与 -8° 旋转视图应不同"


def test_TTA视图兼容单通道输入并校验形状():
    base = pp.preprocess_image(_draw_one())

    # (28, 28, 1) 输入 → 视图仍为 (28, 28)
    views_3d = pp.make_tta_views(base[..., None])
    assert len(views_3d) == 7
    assert all(v.shape == (28, 28) and v.dtype == np.float32 for v in views_3d)
    assert np.array_equal(views_3d[0], base)

    # 超出 [0, 1] 的输入会被裁剪到合法值域
    clipped = pp.make_tta_views(base * 3.0)
    assert float(clipped[0].max()) == 1.0 and float(clipped[0].min()) >= 0.0

    # 全零输入：7 个视图仍全零，不抛异常
    zeros = pp.make_tta_views(np.zeros((28, 28), dtype=np.float32))
    assert len(zeros) == 7 and all(float(v.sum()) == 0.0 for v in zeros)

    # 形状不符合约定 → 中文 ValueError
    for bad in (
        np.zeros((27, 28), dtype=np.float32),
        np.zeros((1, 28, 28), dtype=np.float32),
        np.zeros((28, 28, 3), dtype=np.float32),
    ):
        with pytest.raises(ValueError, match="make_tta_views"):
            pp.make_tta_views(bad)
