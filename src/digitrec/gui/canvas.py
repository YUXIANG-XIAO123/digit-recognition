"""手写画布组件：白底 tk.Canvas + 内部 280×280 PIL 灰度图，支持笔画平滑圆角线、撤销 / 重做、清空与上传图片预览。"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageOps, ImageTk

WHITE = 255  # 内部灰度图背景值（白）
BLACK = 0  # 内部灰度图笔画值（黑）
INK_COLOR = "#000000"  # Tk 画布上的笔画颜色


class DigitCanvas(ttk.Frame):
    """手写画布（ttk.Frame 容器 + 内部居中的正方形 tk.Canvas）。

    - 内部始终保存一张 ``image_size×image_size``（默认 280×280）的灰度图 ``L``：背景 255（白）、笔画 0（黑）；
    - 显示区随容器大小保持正方形居中，鼠标坐标按 ``显示边长 / 内部边长`` 等比映射，落笔在画布外时自动钳制到边缘；
    - 按下即画圆点（保证单击与起点 (0, 0) 不丢笔画），拖动时在 PIL 与 Tk 画布上同步画平滑圆角线；
    - 撤销 / 重做栈：每次落笔前、清空前、上传前保存状态快照（手绘图的 PIL 副本或上传的原图），
      新笔画会清空重做栈；撤销栈最多保留 ``MAX_UNDO``（30）步；
    - 上传图片后进入「上传模式」：显示缩略预览，``get_image()`` 返回上传的原图；此时若再次落笔，
      自动新建白底画布切回手绘模式（上传状态仍可撤销）。
    """

    MAX_UNDO = 30  # 撤销栈最大深度（需求要求至少 20 步）

    def __init__(
        self,
        master: tk.Misc,
        *,
        image_size: int = 280,
        display_size: Optional[int] = None,
        ui_scale: float = 1.0,
        on_change: Optional[Callable[[bool], None]] = None,
        style: str = "CanvasArea.TFrame",
        **kwargs,
    ) -> None:
        """参数：``image_size`` 内部识别图边长；``display_size`` 初始显示边长（默认 360×ui_scale）；
        ``ui_scale`` 高 DPI 缩放系数（仅影响显示尺寸与边框留白，不影响内部 280×280 图像）；
        ``on_change(immediate)`` 内容变化回调（笔画结束 immediate=False，上传 / 撤销 / 重做 / 清空 immediate=True）。
        """
        super().__init__(master, style=style, **kwargs)
        self.image_size = int(image_size)
        self._ui = max(0.5, float(ui_scale))
        self._frame_pad = max(2, int(round(4 * self._ui)))  # 边框 / 留白占用（像素）
        self._min_side = int(round(80 * self._ui))  # 最小显示边长（像素）
        self._on_change = on_change
        self._brush = 14  # 画笔粗细（内部图像像素）
        self._undo: list[tuple[str, object]] = []  # 撤销栈：("hand", PIL 副本) / ("upload", 原图)
        self._redo: list[tuple[str, object]] = []
        self._uploaded: Optional[Image.Image] = None  # 上传的原图（None 表示手绘模式）
        self._image: Image.Image = self._blank()  # 当前手绘图（280×280 "L"，白底黑字）
        self._drawing = False  # 鼠标左键是否按下
        self._last_xy: Optional[tuple[float, float]] = None  # 上一个内部坐标点
        self._side = int(display_size) if display_size is not None else int(round(360 * self._ui))  # 当前显示边长（像素）
        self._photo: Optional[ImageTk.PhotoImage] = None  # 防止 PhotoImage 被 GC
        # 由 App 设置的「保存样本」回调（供快捷键 / 外部按钮触发）
        self.save_sample_callback: Optional[Callable[[], None]] = None

        # 初始请求 360×ui_scale 左右，随容器拉伸；用 grid_propagate(False) 让自身尺寸由外部布局决定
        self.configure(width=self._side + self._frame_pad, height=self._side + self._frame_pad)
        self.grid_propagate(False)

        self._surface = tk.Canvas(
            self,
            bg="#ffffff",
            bd=0,
            highlightthickness=1,
            highlightbackground="#c9d1db",
            cursor="crosshair",
        )
        self._surface.place(relx=0.5, rely=0.5, anchor="center", width=self._side, height=self._side)

        self.bind("<Configure>", self._on_configure)
        self._surface.bind("<ButtonPress-1>", self._on_press)
        self._surface.bind("<B1-Motion>", self._on_drag)
        self._surface.bind("<ButtonRelease-1>", self._on_release)
        self._render()

    # ============================================================ 公共接口
    def get_image(self) -> Image.Image:
        """返回当前用于识别的图像：上传模式返回上传原图副本，手绘模式返回白底黑字 280×280 副本。"""
        if self._uploaded is not None:
            return self._uploaded.copy()
        return self._image.copy()

    def set_image(self, image: Image.Image) -> None:
        """设置上传图片：保留原图用于识别，画布显示缩略预览，并通知 App 立即识别。"""
        if image is None:
            raise ValueError("上传的图片不能为空")
        self._push_undo()
        self._redo.clear()
        self._uploaded = image.copy()
        self._render()
        self._notify(immediate=True)

    def clear(self) -> None:
        """清空画布（回到手绘白底状态）；清空前状态进撤销栈，可撤销。"""
        self._push_undo()
        self._redo.clear()
        self._uploaded = None
        self._image = self._blank()
        self._render()
        self._notify(immediate=True)

    def has_content(self) -> bool:
        """当前是否有可识别内容（上传了图片，或手绘图上存在非白色像素）。"""
        if self._uploaded is not None:
            return True
        return self._image.getextrema()[0] < WHITE

    def set_brush(self, width: int) -> None:
        """设置画笔粗细（内部图像像素，1~64），立即生效。"""
        try:
            value = int(round(float(width)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"画笔粗细必须为数值，收到 {width!r}") from exc
        if value < 1:
            raise ValueError(f"画笔粗细必须为正整数，收到 {width!r}")
        self._brush = min(value, 64)

    def can_undo(self) -> bool:
        """是否还有可撤销的操作（用于按钮启用状态）。"""
        return bool(self._undo)

    def can_redo(self) -> bool:
        """是否还有可重做的操作（用于按钮启用状态）。"""
        return bool(self._redo)

    def undo(self) -> bool:
        """撤销：弹出撤销栈顶恢复上一状态，当前状态压入重做栈；无步可退返回 False。"""
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        kind, payload = self._undo.pop()
        self._restore(kind, payload)
        self._notify(immediate=True)
        return True

    def redo(self) -> bool:
        """重做：从重做栈恢复状态，当前状态压回撤销栈；无步可进返回 False。"""
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        kind, payload = self._redo.pop()
        self._restore(kind, payload)
        self._notify(immediate=True)
        return True

    def trigger_save_sample(self) -> None:
        """触发 App 设置的「保存样本」回调（当前画布图像）。"""
        if callable(self.save_sample_callback):
            self.save_sample_callback()

    # ============================================================ 状态与渲染
    def _blank(self) -> Image.Image:
        """新建一张白底（255）的空白内部画布。"""
        return Image.new("L", (self.image_size, self.image_size), WHITE)

    def _push_undo(self) -> None:
        """把当前状态快照压入撤销栈，超出最大深度时丢弃最旧一条。"""
        self._undo.append(self._snapshot())
        if len(self._undo) > self.MAX_UNDO:
            del self._undo[0]

    def _snapshot(self) -> tuple[str, object]:
        """生成当前状态快照：手绘模式存 PIL 副本，上传模式存原图引用（原图不会被修改）。"""
        if self._uploaded is not None:
            return ("upload", self._uploaded)
        return ("hand", self._image.copy())

    def _restore(self, kind: str, payload: object) -> None:
        """按快照恢复状态并重绘。"""
        if kind == "upload" and isinstance(payload, Image.Image):
            self._uploaded = payload
        elif kind == "hand" and isinstance(payload, Image.Image):
            self._uploaded = None
            self._image = payload.copy()
        else:  # 理论不会发生：保持现状
            return
        self._render()

    def _notify(self, immediate: bool) -> None:
        """通知外部内容已变化（immediate=True 表示应立即识别，否则走防抖）。"""
        if callable(self._on_change):
            self._on_change(bool(immediate))

    def _display_image(self, side: int) -> Image.Image:
        """生成显示用的 side×side 灰度图：手绘模式直接缩放内部图，上传模式把原图等比缩略居中贴白底。"""
        if self._uploaded is not None:
            base = Image.new("L", (side, side), WHITE)
            rgba = self._uploaded.convert("RGBA")
            flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            gray = Image.alpha_composite(flat, rgba).convert("L")
            box = max(8, int(side * 0.84))
            thumb = ImageOps.contain(gray, (box, box), Image.Resampling.LANCZOS)
            base.paste(thumb, ((side - thumb.width) // 2, (side - thumb.height) // 2))
            return base
        if side == self.image_size:
            return self._image.copy()
        return self._image.resize((side, side), Image.Resampling.LANCZOS)

    def _render(self) -> None:
        """用内部图像整体重绘画布（显示缩放、撤销 / 重做、上传、清空后调用）。"""
        side = self._side
        self._photo = ImageTk.PhotoImage(self._display_image(side), master=self._surface)
        self._surface.delete("all")
        self._surface.create_image(0, 0, anchor="nw", image=self._photo)

    def _on_configure(self, event: tk.Event) -> None:
        """容器尺寸变化时保持画布为居中正方形并重绘（随窗口自适应缩放）。"""
        side = max(self._min_side, min(event.width, event.height) - self._frame_pad)
        if side == self._side and self._photo is not None:
            return
        self._side = side
        self._surface.place_configure(width=side, height=side)
        self._render()

    # ============================================================ 坐标与绘制
    @property
    def _scale(self) -> float:
        """显示像素 / 内部图像像素 的比例。"""
        return self._side / float(self.image_size)

    def _to_image(self, x: float, y: float) -> tuple[float, float]:
        """把 Tk 画布坐标换算为内部图像坐标（钳制在图像范围内）。"""
        scale = self._scale
        limit = float(self.image_size)
        return min(max(x / scale, 0.0), limit), min(max(y / scale, 0.0), limit)

    def _draw_dot(self, ix: float, iy: float) -> None:
        """在内部坐标 (ix, iy) 画一个圆点（按下即画，保证单击也有笔画）。"""
        radius = self._brush / 2.0
        ImageDraw.Draw(self._image).ellipse(
            [ix - radius, iy - radius, ix + radius, iy + radius], fill=BLACK
        )
        scale = self._scale
        diameter = max(2.0, self._brush * scale)
        cx, cy = ix * scale, iy * scale
        self._surface.create_oval(
            cx - diameter / 2.0,
            cy - diameter / 2.0,
            cx + diameter / 2.0,
            cy + diameter / 2.0,
            fill=INK_COLOR,
            outline=INK_COLOR,
        )

    def _draw_segment(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """画一段笔画：PIL 上画直线 + 两端圆帽，Tk 画布上画同坐标的平滑圆角线。"""
        width = self._brush
        draw = ImageDraw.Draw(self._image)
        draw.line([(x0, y0), (x1, y1)], fill=BLACK, width=width)
        radius = width / 2.0
        for px, py in ((x0, y0), (x1, y1)):  # 圆帽：让线两端与连接处保持圆润
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=BLACK)
        scale = self._scale
        self._surface.create_line(
            x0 * scale,
            y0 * scale,
            x1 * scale,
            y1 * scale,
            fill=INK_COLOR,
            width=max(1, int(round(width * scale))),
            capstyle=tk.ROUND,
            joinstyle=tk.ROUND,
            smooth=True,
        )

    # ============================================================ 鼠标事件
    def _on_press(self, event: tk.Event) -> None:
        """按下左键：保存撤销快照（清空重做栈），上传模式则切回手绘白底，然后画下笔点。"""
        self._push_undo()
        self._redo.clear()
        if self._uploaded is not None:
            # 上传后再次落笔：新建白底画布切回手绘模式（刚压入的上传状态仍可撤销）
            self._uploaded = None
            self._image = self._blank()
            self._render()
        self._drawing = True
        ix, iy = self._to_image(self._surface.canvasx(event.x), self._surface.canvasy(event.y))
        self._last_xy = (ix, iy)
        self._draw_dot(ix, iy)

    def _on_drag(self, event: tk.Event) -> None:
        """拖动：从上一点到当前点画一段笔画。"""
        if not self._drawing or self._last_xy is None:
            return
        ix, iy = self._to_image(self._surface.canvasx(event.x), self._surface.canvasy(event.y))
        last_x, last_y = self._last_xy
        if abs(ix - last_x) < 1e-3 and abs(iy - last_y) < 1e-3:
            return
        self._draw_segment(last_x, last_y, ix, iy)
        self._last_xy = (ix, iy)

    def _on_release(self, event: tk.Event) -> None:
        """松开左键：补画最后一段并通知外部（走 250ms 防抖自动识别）。"""
        if not self._drawing:
            return
        if self._last_xy is not None:
            ix, iy = self._to_image(self._surface.canvasx(event.x), self._surface.canvasy(event.y))
            last_x, last_y = self._last_xy
            if abs(ix - last_x) > 1e-3 or abs(iy - last_y) > 1e-3:
                self._draw_segment(last_x, last_y, ix, iy)
        self._drawing = False
        self._last_xy = None
        self._notify(immediate=False)
