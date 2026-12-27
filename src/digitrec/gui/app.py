"""手写数字识别桌面 GUI 主窗口（Tkinter / ttk）：画布 + 模型与模式选择 + 结果面板 + 预处理步骤 + 历史 + 保存样本。

线程模型：
- 主线程只做界面；识别在 daemon 后台线程执行（加载模型 / 预处理 / 推理 / 生成步骤缩略图）；
- 后台线程完成后把 ``(generation, result, steps, error)`` 放入 ``queue.Queue``；
- 主线程用 ``root.after(50, _poll)`` 轮询队列并更新界面；
- 同一时刻只允许一个识别任务（``_busy``）；忙时的新触发记 ``_pending``，完成后自动按最新画布补识别一次；
- ``_generation`` 用于丢弃过期结果（例如识别期间用户又改了画布或清空）。

高 DPI：``run()`` 在创建 Tk 之前开启 Windows DPI 感知；随后按屏幕实际 DPI 计算缩放系数 ``ui_scale``
（96 DPI = 1.0，200% 缩放 = 2.0），把窗口 / 间距 / 进度条 / 缩略图等像素常量等比放大；
字号以磅（point）指定，Tk 会自动随 DPI 放大，因此两者保持同一比例，不会出现“大字挤小框”。
"""
from __future__ import annotations

import ctypes
import queue
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, simpledialog, ttk
from typing import Optional

from PIL import Image, ImageOps, ImageTk

from .. import config, infer, paths, preprocess
from . import helpers
from .canvas import DigitCanvas

# ============================================================ 常量（96 DPI 下的逻辑像素，实际使用时乘 ui_scale）
WINDOW_TITLE = "手写数字识别系统 · Ultimate 决定版"
WINDOW_SIZE = (1100, 720)  # 默认窗口尺寸
MIN_WINDOW_SIZE = (960, 640)  # 最小窗口尺寸
DEBOUNCE_MS = 250  # 笔画结束后自动识别的防抖延迟
POLL_MS = 50  # 主线程轮询后台识别结果的间隔
HISTORY_LIMIT = 8  # 历史记录保留条数
MAX_STEPS = 6  # 预处理步骤最多展示的缩略图个数
STEP_THUMB = 64  # 步骤缩略图边长（像素）
BAR_WIDTH = 160  # Top-3 概率条宽度（像素）
LOW_CONFIDENCE_MSG = "可能不是数字"  # 置信度低于阈值时的提示
DEFAULT_STATUS = "在左侧画布手写数字，松开鼠标自动识别"
NO_MODEL_HINT = "未找到模型权重，请先运行：python -m digitrec.train --model cnn"
NO_MODEL_OPTION = "未找到模型权重"
BRUSH_CHOICES = ("6", "10", "14", "18", "24")
DEFAULT_BRUSH = "14"
FONT_CANDIDATES = ("Microsoft YaHei UI", "Segoe UI", "TkDefaultFont")

# 统一浅色配色：浅灰背景 + 白色卡片 + 深蓝主色
COLORS = {
    "bg": "#f5f6f8",
    "card": "#ffffff",
    "accent": "#1f4e79",
    "accent_active": "#275f91",
    "accent_pressed": "#173c5e",
    "accent_light": "#e8f0f8",
    "bar_bg": "#e9edf2",
    "bar_other": "#8fb3d1",
    "border": "#d9dee5",
    "text": "#1f2933",
    "muted": "#6b7280",
    "warn": "#d9534f",
    "status_bg": "#e9edf2",
    "disabled": "#9aa5b1",
    "disabled_bg": "#eef1f5",
}


# ============================================================ 平台与主题
def enable_dpi_awareness() -> None:
    """Windows 高 DPI 感知（须在创建 Tk 之前调用）；非 Windows 或调用失败时静默跳过。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # PROCESS_SYSTEM_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # 旧版 Windows 回退
        except Exception:
            pass


def ui_scale(root: tk.Misc) -> float:
    """界面缩放系数：屏幕 DPI / 96（96 DPI = 1.0，200% 缩放 = 2.0），最小为 1.0。"""
    try:
        dpi = float(root.winfo_fpixels("1i"))
    except (tk.TclError, ValueError):
        return 1.0
    if not (dpi > 0):
        return 1.0
    return max(1.0, round(dpi / 96.0, 2))


def _pick_font_family(root: tk.Misc) -> str:
    """按优先级挑选界面字体：Microsoft YaHei UI → Segoe UI → TkDefaultFont（实际可用族名）。"""
    try:
        families = set(tkfont.families(root))
    except tk.TclError:
        families = set()
    for name in FONT_CANDIDATES:
        if name in families:
            return name
    return "TkDefaultFont"


def _setup_styles(root: tk.Misc, scale: float = 1.0) -> str:
    """统一配置 ttk 主题与样式（只设置一次），返回选用的字体族名。``scale`` 为 DPI 缩放系数。"""
    family = _pick_font_family(root)
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")  # clam 对颜色的可控性最好
    c = COLORS

    def px(value: float) -> int:
        """逻辑像素 → 实际像素。"""
        return int(round(value * scale))

    def pads(*values: float) -> tuple[int, ...]:
        """逻辑像素的内边距组 → 实际像素。"""
        return tuple(int(round(v * scale)) for v in values)

    # ---- 全局默认
    style.configure(
        ".",
        background=c["bg"],
        foreground=c["text"],
        font=(family, 10),
        bordercolor=c["border"],
        darkcolor=c["border"],
        lightcolor="#ffffff",
        troughcolor="#e3e8ee",
        focuscolor=c["accent"],
    )

    # ---- 容器
    style.configure("App.TFrame", background=c["bg"])
    style.configure("Card.TFrame", background=c["card"])
    style.configure("CanvasArea.TFrame", background=c["card"])
    style.configure("Status.TFrame", background=c["status_bg"])

    # ---- 文本标签（卡片底色；字号为磅，Tk 自动随 DPI 放大）
    style.configure("Title.TLabel", background=c["card"], foreground=c["accent"], font=(family, 15, "bold"))
    style.configure("Subtitle.TLabel", background=c["card"], foreground=c["muted"], font=(family, 9))
    style.configure("Card.TLabel", background=c["card"], foreground=c["text"], font=(family, 10))
    style.configure("Muted.TLabel", background=c["card"], foreground=c["muted"], font=(family, 9))
    style.configure("Caption.TLabel", background=c["card"], foreground=c["muted"], font=(family, 8))
    style.configure("Digit.TLabel", background=c["card"], foreground=c["accent"], font=(family, 72, "bold"))
    style.configure("Conf.TLabel", background=c["card"], foreground=c["text"], font=(family, 12, "bold"))
    style.configure("Hint.TLabel", background=c["card"], foreground=c["muted"], font=(family, 9), padding=pads(0, 2))
    style.configure("Warn.TLabel", background=c["card"], foreground=c["warn"], font=(family, 10, "bold"), padding=pads(0, 2))
    style.configure("Status.TLabel", background=c["status_bg"], foreground=c["text"], font=(family, 9))
    style.configure("StatusMuted.TLabel", background=c["status_bg"], foreground=c["muted"], font=(family, 9))

    # ---- 按钮：普通工具按钮 + 深蓝主按钮
    style.configure(
        "TButton",
        background=c["card"],
        foreground=c["text"],
        font=(family, 10),
        padding=pads(8, 5),
        bordercolor=c["border"],
        lightcolor=c["card"],
        darkcolor=c["card"],
        relief="flat",
        borderwidth=1,
    )
    style.map(
        "TButton",
        background=[("disabled", c["disabled_bg"]), ("pressed", "#dbe5ef"), ("active", "#eaf1f8")],
        foreground=[("disabled", c["disabled"])],
        bordercolor=[("active", c["accent"]), ("disabled", c["border"])],
    )
    style.configure("Tool.TButton", padding=pads(6, 5))
    style.configure(
        "Accent.TButton",
        background=c["accent"],
        foreground="#ffffff",
        font=(family, 10, "bold"),
        padding=pads(20, 6),
        bordercolor=c["accent"],
        lightcolor=c["accent"],
        darkcolor=c["accent"],
    )
    style.map(
        "Accent.TButton",
        background=[("disabled", "#a9bdd0"), ("pressed", c["accent_pressed"]), ("active", c["accent_active"])],
        foreground=[("disabled", "#f0f4f8"), ("active", "#ffffff")],
        bordercolor=[("disabled", "#a9bdd0"), ("active", c["accent_active"])],
    )

    # ---- 下拉框（只读态保持白底黑字，避免选中态变蓝）
    style.configure(
        "TCombobox",
        padding=pads(6, 3),
        arrowsize=px(14),
        fieldbackground=c["card"],
        background=c["card"],
        foreground=c["text"],
        selectbackground=c["card"],
        selectforeground=c["text"],
        bordercolor=c["border"],
        arrowcolor=c["accent"],
        relief="flat",
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", c["card"]), ("disabled", c["disabled_bg"])],
        foreground=[("disabled", c["disabled"]), ("readonly", c["text"])],
        selectbackground=[("readonly", c["card"]), ("disabled", c["disabled_bg"])],
        selectforeground=[("readonly", c["text"])],
        bordercolor=[("focus", c["accent"]), ("active", c["accent"]), ("disabled", c["border"])],
        arrowcolor=[("disabled", c["disabled"])],
    )
    root.option_add("*TCombobox*Listbox.font", (family, 10))
    root.option_add("*TCombobox*Listbox.background", c["card"])
    root.option_add("*TCombobox*Listbox.foreground", c["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    # ---- 卡片式分组框
    style.configure(
        "Card.TLabelframe",
        background=c["card"],
        bordercolor=c["border"],
        lightcolor=c["card"],
        darkcolor=c["card"],
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "Card.TLabelframe.Label",
        background=c["card"],
        foreground=c["accent"],
        font=(family, 10, "bold"),
    )

    # ---- 历史记录表格
    style.configure(
        "Treeview",
        background=c["card"],
        fieldbackground=c["card"],
        foreground=c["text"],
        rowheight=px(26),
        font=(family, 10),
        bordercolor=c["border"],
        borderwidth=0,
        relief="flat",
    )
    style.map(
        "Treeview",
        background=[("selected", c["accent_light"])],
        foreground=[("selected", c["text"])],
    )
    style.configure(
        "Treeview.Heading",
        background="#eef2f7",
        foreground=c["accent"],
        font=(family, 9, "bold"),
        relief="flat",
        padding=pads(6, 4),
        bordercolor=c["border"],
    )
    style.map("Treeview.Heading", background=[("active", c["accent_light"])])
    style.configure(
        "Vertical.TScrollbar",
        background="#cfd6de",
        troughcolor=c["card"],
        bordercolor=c["card"],
        arrowcolor=c["muted"],
        relief="flat",
        arrowsize=px(12),
    )
    return family


# ============================================================ 主窗口
class App(ttk.Frame):
    """手写数字识别主界面。

    用法::

        root = tk.Tk()
        app = App(root)            # 默认使用 artifacts/ 下的默认模型（懒加载，不阻塞启动）
        root.mainloop()
    """

    def __init__(self, root: tk.Misc, predictor: Optional[infer.Predictor] = None) -> None:
        self._ui = ui_scale(root)  # 高 DPI 缩放系数（96 DPI = 1.0）
        self._family = _setup_styles(root, self._ui)  # 注册表
        super().__init__(root, style="App.TFrame")
        self.root = root
        self._config_window()

        # ---- 推理器与可用模型（不加载权重，仅探测文件）
        self.predictor = predictor if predictor is not None else infer.Predictor(
            model_name=config.DEFAULT_MODEL, models_dir=paths.ARTIFACTS_DIR
        )
        self._models_dir = self.predictor.models_dir
        self._available = infer.available_models(self._models_dir)
        self._has_models = bool(self._available)
        self._model_options: dict[str, str] = {}  # 下拉显示文案 → 模型名
        if self._has_models:
            preferred = self.predictor.model_name if self.predictor.model_name in self._available else config.DEFAULT_MODEL
            self._default_model = helpers.pick_default_model(self._available, preferred)
            if self._default_model:
                self.predictor.model_name = self._default_model
        else:
            self._default_model = ""
        self._step_size = self._px(STEP_THUMB)  # 步骤缩略图实际像素边长
        self._bar_width = self._px(BAR_WIDTH)  # Top-3 概率条实际像素宽度

        # ---- 状态变量
        self._mode_var = tk.StringVar(master=self, value=helpers.MODE_LABELS["single"])
        self._model_var = tk.StringVar(master=self)
        self._brush_var = tk.StringVar(master=self, value=DEFAULT_BRUSH)
        self._status_var = tk.StringVar(master=self)
        self._detail_var = tk.StringVar(master=self)
        self._digit_var = tk.StringVar(master=self, value="—")
        self._conf_var = tk.StringVar(master=self, value="置信度 —")
        self._hint_var = tk.StringVar(master=self, value="")

        # ---- 线程 / 队列状态
        self._queue: "queue.Queue[tuple[int, object, list, object]]" = queue.Queue()
        self._busy = False  # 是否有后台识别任务在跑
        self._pending = False  # 忙期间是否又来了新触发（完成后自动补跑）
        self._generation = 0  # 识别请求代次，用于丢弃过期结果
        self._debounce_id: Optional[str] = None  # 防抖 after id
        self._poll_id: Optional[str] = None  # 轮询 after id

        # ---- 面板状态
        self._history_entries: list[str] = []
        self._history_seq = 0
        self._top3_rows: list[tk.Widget] = []
        self._step_photos: list[ImageTk.PhotoImage] = []  # 保持引用，防止缩略图被 GC

        # ---- 构建界面
        self._build_ui()
        self._bind_shortcuts()
        self._update_detail()
        self._status_var.set(DEFAULT_STATUS if self._has_models else NO_MODEL_HINT)
        self._refresh_tool_buttons()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ============================================================ 缩放工具
    def _px(self, value: float) -> int:
        """逻辑像素 → 按 DPI 缩放后的实际像素（整数）。"""
        return int(round(value * self._ui))

    def _pads(self, *values: float) -> tuple[int, ...]:
        """逻辑像素内边距组 → 按 DPI 缩放后的实际像素组。"""
        return tuple(int(round(v * self._ui)) for v in values)

    # ============================================================ 窗口配置
    def _config_window(self) -> None:
        """设置标题、背景色、最小尺寸，并按屏幕大小居中摆放默认 1100×720（逻辑像素）窗口。"""
        root = self.root
        root.title(WINDOW_TITLE)
        root.configure(bg=COLORS["bg"])
        min_w, min_h = self._px(MIN_WINDOW_SIZE[0]), self._px(MIN_WINDOW_SIZE[1])
        root.minsize(min_w, min_h)
        try:
            screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        except tk.TclError:
            screen_w, screen_h = self._px(WINDOW_SIZE[0]) + self._px(60), self._px(WINDOW_SIZE[1]) + self._px(80)
        width = min(self._px(WINDOW_SIZE[0]), max(min_w, screen_w - self._px(60)))
        height = min(self._px(WINDOW_SIZE[1]), max(min_h, screen_h - self._px(80)))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 3)
        root.geometry(f"{width}x{height}+{x}+{y}")

    # ============================================================ 界面搭建
    def _build_ui(self) -> None:
        """整体布局：顶部栏（row 0）/ 主区（row 1，自适应）/ 状态栏（row 2）。"""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_topbar()
        self._build_main()
        self._build_statusbar()
        self.pack(fill="both", expand=True)

    def _build_topbar(self) -> None:
        """顶部栏：左侧标题与副标题，右侧模型下拉、模式下拉与「识别」按钮。"""
        top = ttk.Frame(self, style="Card.TFrame", padding=self._pads(18, 10))
        top.grid(row=0, column=0, sticky="ew", padx=self._px(12), pady=(self._px(12), self._px(8)))
        top.columnconfigure(1, weight=1)

        title_box = ttk.Frame(top, style="Card.TFrame")
        title_box.grid(row=0, column=0, sticky="w")
        ttk.Label(title_box, text="手写数字识别", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_box, text="CNN · MNIST · TensorFlow/Keras", style="Subtitle.TLabel").pack(anchor="w", pady=(self._px(1), 0))

        controls = ttk.Frame(top, style="Card.TFrame")
        controls.grid(row=0, column=1, sticky="e")

        # ---- 模型下拉：显示「名称 · 准确率」，无 metrics 只显示名称，无权重则禁用
        ttk.Label(controls, text="模型", style="Card.TLabel").pack(side="left")
        if self._has_models:
            displays: list[str] = []
            for name in self._available:
                display = helpers.format_model_option(name, infer.model_accuracy(name, self._models_dir))
                displays.append(display)
                self._model_options[display] = name
            current = next(d for d, n in self._model_options.items() if n == self._default_model)
            self._model_var.set(current)
            self._model_combo = ttk.Combobox(
                controls, textvariable=self._model_var, values=displays, state="readonly",
                width=20, font=(self._family, 10),
            )
        else:
            self._model_var.set(NO_MODEL_OPTION)
            self._model_combo = ttk.Combobox(
                controls, textvariable=self._model_var, values=[NO_MODEL_OPTION], state="disabled",
                width=20, font=(self._family, 10),
            )
        self._model_combo.pack(side="left", padx=(self._px(6), self._px(14)))
        self._model_combo.bind("<<ComboboxSelected>>", self._on_model_change)

        # ---- 模式下拉
        ttk.Label(controls, text="模式", style="Card.TLabel").pack(side="left")
        self._mode_combo = ttk.Combobox(
            controls, textvariable=self._mode_var, values=list(helpers.MODE_LABELS.values()),
            state="readonly", width=12, font=(self._family, 10),
        )
        self._mode_combo.pack(side="left", padx=(self._px(6), self._px(14)))
        self._mode_combo.bind("<<ComboboxSelected>>", self._on_mode_change)

        # ---- 手动识别按钮（主流程靠自动识别，保留手动兜底）
        self._recognize_btn = ttk.Button(
            controls, text="识别", style="Accent.TButton", command=self._on_recognize_click, takefocus=False
        )
        self._recognize_btn.pack(side="left")

    def _build_main(self) -> None:
        """主区：左右等宽自适应两栏（左 = 画布卡片，右 = 结果 / 预处理步骤 / 历史卡片）。"""
        main = ttk.Frame(self, style="App.TFrame")
        main.grid(row=1, column=0, sticky="nsew", padx=self._px(12), pady=(0, self._px(8)))
        main.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1, uniform="main")
        main.columnconfigure(1, weight=1, uniform="main")

        # ---- 左栏：画布 + 工具行
        left = ttk.Frame(main, style="Card.TFrame", padding=self._px(12))
        left.grid(row=0, column=0, sticky="nsew", padx=(0, self._px(5)))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.canvas = DigitCanvas(left, ui_scale=self._ui, on_change=self._on_canvas_change)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.save_sample_callback = self._on_save_sample
        self._build_toolbar(left)

        # ---- 右栏：结果卡片（固定）/ 预处理步骤卡片（固定）/ 历史卡片（吸收剩余高度）
        right = ttk.Frame(main, style="App.TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(self._px(5), 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)
        self._build_result_card(right)
        self._build_steps_card(right)
        self._build_history_card(right)

    def _build_toolbar(self, parent: ttk.Frame) -> None:
        """画布下方工具行：第一行画笔粗细 + 提示，第二行撤销 / 重做 / 清空 / 上传图片 / 保存样本。"""
        tools = ttk.Frame(parent, style="Card.TFrame")
        tools.grid(row=1, column=0, sticky="ew", pady=(self._px(10), 0))
        tools.columnconfigure(0, weight=1)

        row_brush = ttk.Frame(tools, style="Card.TFrame")
        row_brush.grid(row=0, column=0, sticky="ew", pady=(0, self._px(6)))
        ttk.Label(row_brush, text="画笔粗细", style="Card.TLabel").pack(side="left")
        self._brush_combo = ttk.Combobox(
            row_brush, textvariable=self._brush_var, values=list(BRUSH_CHOICES), state="readonly",
            width=4, font=(self._family, 10),
        )
        self._brush_combo.pack(side="left", padx=(self._px(6), 0))
        self._brush_combo.bind("<<ComboboxSelected>>", self._on_brush_change)
        ttk.Label(row_brush, text="松手自动识别 · Ctrl+Z 撤销", style="Muted.TLabel").pack(side="right")

        row_tools = ttk.Frame(tools, style="Card.TFrame")
        row_tools.grid(row=1, column=0, sticky="ew")
        for i in range(5):
            row_tools.columnconfigure(i, weight=1, uniform="tool")
        self._undo_btn = ttk.Button(row_tools, text="撤销", style="Tool.TButton", command=self._on_undo, takefocus=False)
        self._redo_btn = ttk.Button(row_tools, text="重做", style="Tool.TButton", command=self._on_redo, takefocus=False)
        self._clear_btn = ttk.Button(row_tools, text="清空", style="Tool.TButton", command=self._on_clear, takefocus=False)
        self._upload_btn = ttk.Button(row_tools, text="上传图片", style="Tool.TButton", command=self._on_upload, takefocus=False)
        self._save_btn = ttk.Button(row_tools, text="保存样本", style="Tool.TButton", command=self._on_save_sample, takefocus=False)
        for i, btn in enumerate((self._undo_btn, self._redo_btn, self._clear_btn, self._upload_btn, self._save_btn)):
            btn.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else self._px(5), 0))

    def _build_result_card(self, parent: ttk.Frame) -> None:
        """结果卡片：左侧超大数字 + 置信度 + 低置信提示，右侧 Top-3 候选条形列表。"""
        card = ttk.Frame(parent, style="Card.TFrame", padding=self._pads(14, 8))
        card.grid(row=0, column=0, sticky="ew", pady=(0, self._px(6)))
        card.columnconfigure(1, weight=1)

        digit_box = ttk.Frame(card, style="Card.TFrame")
        digit_box.grid(row=0, column=0, sticky="ns", padx=(0, self._px(16)))
        self._digit_label = ttk.Label(digit_box, textvariable=self._digit_var, style="Digit.TLabel", width=2, anchor="center")
        self._digit_label.pack()
        self._conf_label = ttk.Label(digit_box, textvariable=self._conf_var, style="Conf.TLabel", anchor="center")
        self._conf_label.pack()
        self._hint_label = ttk.Label(digit_box, textvariable=self._hint_var, style="Hint.TLabel", anchor="center")
        self._hint_label.pack()

        top3_box = ttk.Frame(card, style="Card.TFrame")
        top3_box.grid(row=0, column=1, sticky="nsew")
        ttk.Label(top3_box, text="Top-3 候选", style="Muted.TLabel").pack(anchor="w")
        self._top3_box = ttk.Frame(top3_box, style="Card.TFrame")
        self._top3_box.pack(fill="both", expand=True, pady=(self._px(4), 0))
        self._show_top3_placeholder()

    def _build_steps_card(self, parent: ttk.Frame) -> None:
        """预处理步骤卡片：最多 6 张 64×64（逻辑像素）缩略图，单行 6 列网格，下方带短标题（省出高度给历史记录）。"""
        card = ttk.Labelframe(parent, text="预处理步骤", style="Card.TLabelframe", padding=self._pads(10, 2))
        card.grid(row=1, column=0, sticky="ew", pady=(0, self._px(6)))
        card.columnconfigure(0, weight=1)
        box = ttk.Frame(card, style="Card.TFrame")
        box.grid(row=0, column=0, sticky="ew")
        for i in range(6):
            box.columnconfigure(i, weight=1, uniform="step")
        self._steps_box = box
        self._update_steps_panel([])

    def _build_history_card(self, parent: ttk.Frame) -> None:
        """历史记录卡片：表格显示最近 8 次成功识别（最新在上），带纵向滚动条。"""
        card = ttk.Labelframe(parent, text="历史记录（最近 8 次，最新在上）", style="Card.TLabelframe", padding=self._pads(12, 6))
        card.grid(row=2, column=0, sticky="nsew")
        card.rowconfigure(0, weight=1)
        card.columnconfigure(0, weight=1)
        self._history_tree = ttk.Treeview(card, columns=("entry",), show="headings", height=4, selectmode="browse")
        self._history_tree.heading("entry", text="识别结果", anchor="w")
        self._history_tree.column("entry", anchor="w", width=self._px(320), minwidth=self._px(200), stretch=True)
        scroll = ttk.Scrollbar(card, orient="vertical", command=self._history_tree.yview)
        self._history_tree.configure(yscrollcommand=scroll.set)
        self._history_tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

    def _build_statusbar(self) -> None:
        """底部状态栏：左侧状态文本，右侧当前模型 / 模式。"""
        bar = ttk.Frame(self, style="Status.TFrame", padding=self._pads(14, 6))
        bar.grid(row=2, column=0, sticky="ew")
        bar.columnconfigure(0, weight=1)
        ttk.Label(bar, textvariable=self._status_var, style="Status.TLabel", anchor="w").grid(row=0, column=0, sticky="w")
        ttk.Label(bar, textvariable=self._detail_var, style="StatusMuted.TLabel", anchor="e").grid(
            row=0, column=1, sticky="e", padx=(self._px(12), 0)
        )

    def _bind_shortcuts(self) -> None:
        """全局快捷键：Ctrl+Z 撤销、Ctrl+Y / Ctrl+Shift+Z 重做、Ctrl+O 上传、Ctrl+S 保存样本、Ctrl+Enter 识别。"""
        self.root.bind("<Control-z>", lambda _e: self._on_undo())
        self.root.bind("<Control-y>", lambda _e: self._on_redo())
        self.root.bind("<Control-Z>", lambda _e: self._on_redo())  # Ctrl+Shift+Z
        self.root.bind("<Control-o>", lambda _e: self._on_upload())
        self.root.bind("<Control-s>", lambda _e: self._on_save_sample())
        self.root.bind("<Control-Return>", lambda _e: self._on_recognize_click())

    # ============================================================ 按钮状态与详情
    @staticmethod
    def _set_enabled(button: ttk.Button, enabled: bool) -> None:
        """启用 / 禁用 ttk 按钮。"""
        button.state(["!disabled"] if enabled else ["disabled"])

    def _refresh_tool_buttons(self) -> None:
        """根据画布栈、模型可用性与忙标志刷新各按钮启用状态。"""
        self._set_enabled(self._undo_btn, self.canvas.can_undo())
        self._set_enabled(self._redo_btn, self.canvas.can_redo())
        self._set_enabled(self._upload_btn, True)
        self._set_enabled(self._clear_btn, True)
        self._set_enabled(self._save_btn, self._has_models)
        self._set_enabled(self._recognize_btn, self._has_models and not self._busy)

    def _update_detail(self) -> None:
        """更新状态栏右侧的当前模型 / 模式文本。"""
        if not self._has_models:
            self._detail_var.set("模型 未加载")
        else:
            self._detail_var.set(f"模型 {self.predictor.model_name} · 模式 {self._mode_var.get()}")

    # ============================================================ 画布回调与防抖
    def _on_canvas_change(self, immediate: bool) -> None:
        """画布内容变化回调：immediate=True 立即识别，否则 250ms 防抖后识别。"""
        self._refresh_tool_buttons()
        if not self._has_models:
            self._cancel_debounce()
            self._status_var.set(NO_MODEL_HINT)
            return
        self._cancel_debounce()
        if immediate:
            self._request_recognition()
        else:
            self._debounce_id = self.root.after(DEBOUNCE_MS, self._on_debounce)

    def _on_debounce(self) -> None:
        """防抖计时到点：发起识别。"""
        self._debounce_id = None
        self._request_recognition()

    def _cancel_debounce(self) -> None:
        """取消尚未触发的防抖计时器。"""
        if self._debounce_id is not None:
            try:
                self.root.after_cancel(self._debounce_id)
            except tk.TclError:
                pass
            self._debounce_id = None

    def _on_brush_change(self, _event: object = None) -> None:
        """画笔粗细下拉变化：立即生效。"""
        try:
            self.canvas.set_brush(int(self._brush_var.get()))
        except (ValueError, TypeError) as exc:
            self._status_var.set(f"画笔粗细无效：{helpers.describe_error(exc)}")

    # ============================================================ 交互事件
    def _on_undo(self) -> None:
        """撤销按钮 / Ctrl+Z：画布内部会触发识别刷新结果。"""
        if not self.canvas.undo():
            self._status_var.set("没有可撤销的操作")

    def _on_redo(self) -> None:
        """重做按钮 / Ctrl+Y：画布内部会触发识别刷新结果。"""
        if not self.canvas.redo():
            self._status_var.set("没有可重做的操作")

    def _on_clear(self) -> None:
        """清空按钮：清空画布（可撤销），随后识别空白图以复位结果面板。"""
        self.canvas.clear()

    def _on_upload(self) -> None:
        """上传图片按钮 / Ctrl+O：选择 png/jpg/jpeg/bmp，显示预览并立即识别。"""
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择手写数字图片",
            filetypes=[
                ("图片文件", "*.png *.jpg *.jpeg *.bmp"),
                ("PNG 图片", "*.png"),
                ("JPEG 图片", "*.jpg *.jpeg"),
                ("BMP 图片", "*.bmp"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return
        try:
            with Image.open(path) as img:
                img.load()
                pil = ImageOps.exif_transpose(img).copy()
        except Exception as exc:  # 文件损坏、格式不支持等
            self._status_var.set(f"打开图片失败：{helpers.describe_error(exc)}")
            return
        self._status_var.set(f"已上传：{Path(path).name}")
        self.canvas.set_image(pil)  # 内部触发 on_change(True) → 立即识别

    def _on_save_sample(self) -> None:
        """保存样本按钮 / Ctrl+S：询问真实标签，把当前识别源预处理成 28×28 后保存到 data/user_samples/<label>/。"""
        if not self.canvas.has_content():
            self._status_var.set("画布为空，无法保存样本")
            return
        label = simpledialog.askinteger(
            "保存样本", "该手写数字的真实标签 (0-9)：", parent=self.root, minvalue=0, maxvalue=9
        )
        if label is None:  # 用户取消
            return
        try:
            image28 = preprocess.preprocess_image(self.canvas.get_image())
            if float(image28.max()) <= 0.0:  # 预处理后无有效笔画
                self._status_var.set("未检测到有效笔画，未保存样本")
                return
            saved = helpers.save_user_sample(image28, label)
        except Exception as exc:
            self._status_var.set(f"保存样本失败：{helpers.describe_error(exc)}")
            return
        self._status_var.set(f"样本已保存：{helpers.relative_display_path(saved)}")

    def _on_recognize_click(self) -> None:
        """「识别」按钮 / Ctrl+Enter：对当前画布立即识别（空白画布给出提示）。"""
        if not self._has_models:
            self._status_var.set(NO_MODEL_HINT)
            return
        if not self.canvas.has_content():
            self._status_var.set("画布为空，请先手写或上传图片")
            return
        self._request_recognition()

    def _on_model_change(self, _event: object = None) -> None:
        """模型下拉切换：更新 predictor.model_name，有内容则重新识别。"""
        if not self._has_models:
            return
        name = self._model_options.get(self._model_var.get())
        if name is None:
            return
        if name != self.predictor.model_name:
            self.predictor.model_name = name
            self._update_detail()
            self._status_var.set(f"已切换模型：{name}")
            if self.canvas.has_content():
                self._request_recognition()
        else:
            self._update_detail()

    def _on_mode_change(self, _event: object = None) -> None:
        """模式下拉切换：更新详情并在有内容时重新识别。"""
        self._update_detail()
        if not self._has_models:
            self._status_var.set(NO_MODEL_HINT)
            return
        self._status_var.set(f"已切换模式：{self._mode_var.get()}")
        if self.canvas.has_content():
            self._request_recognition()

    # ============================================================ 识别请求与后台线程
    def _request_recognition(self) -> None:
        """发起一次识别：忙时记 pending，空闲时取画布图副本并启动后台线程。"""
        self._cancel_debounce()
        if not self._has_models:
            self._status_var.set(NO_MODEL_HINT)
            return
        if self._busy:
            self._pending = True
            return
        image = self.canvas.get_image()  # 取副本，后台线程与 UI 互不干扰
        mode = helpers.label_to_mode(self._mode_var.get())
        self._generation += 1
        generation = self._generation
        self._busy = True
        self._pending = False
        self._status_var.set("识别中…")
        self._refresh_tool_buttons()
        worker = threading.Thread(
            target=self._worker, args=(generation, image, mode), name="digitrec-infer", daemon=True
        )
        worker.start()
        self._schedule_poll()

    def _worker(self, generation: int, image: Image.Image, mode: str) -> None:
        """后台线程：推理 + 生成预处理步骤缩略图，结果（含异常信息）放入队列。"""
        result = None
        steps: list[helpers.StepThumb] = []
        error: Optional[str] = None
        try:
            result = self.predictor.predict(image, mode=mode)
            prepared = preprocess.preprocess_detailed(image)
            selected = helpers.pick_steps(prepared.steps, limit=MAX_STEPS)
            steps = [
                (helpers.short_step_name(name), helpers.render_step_thumbnail(arr, self._step_size))
                for name, arr in selected
            ]
        except Exception as exc:  # 后台线程任何异常都转成中文提示回传 UI，不让线程静默崩溃
            error = helpers.describe_error(exc)
        self._queue.put((generation, result, steps, error))

    def _schedule_poll(self) -> None:
        """安排下一次队列轮询（若尚未安排）。"""
        if self._poll_id is None:
            self._poll_id = self.root.after(POLL_MS, self._poll)

    def _poll(self) -> None:
        """主线程轮询识别结果：应用结果 / 错误，并在有 pending 时自动补跑。"""
        self._poll_id = None
        try:
            generation, result, steps, error = self._queue.get_nowait()
        except queue.Empty:
            if self._busy:
                self._schedule_poll()
            return
        self._busy = False
        if generation == self._generation:  # 过期结果（画布已再次变化）直接丢弃
            if error is not None:
                self._show_error(str(error))
            elif result is not None:
                self._apply_result(result, steps)
        if self._pending:
            self._pending = False
            self._request_recognition()
        else:
            self._refresh_tool_buttons()

    # ============================================================ 结果展示
    def _apply_result(self, result: infer.PredictionResult, steps: list[helpers.StepThumb]) -> None:
        """应用一次成功识别：更新结果面板、步骤缩略图、状态栏与历史。"""
        self._update_result_panel(result)
        self._update_steps_panel(steps)
        self._status_var.set(helpers.summarize_prediction(result))
        if not result.is_empty and result.digit >= 0:
            self._append_history(result)

    def _update_result_panel(self, result: Optional[infer.PredictionResult]) -> None:
        """更新超大数字、置信度、低置信提示与 Top-3 列表。"""
        self._clear_top3()
        if result is None or result.is_empty or result.digit < 0:
            self._digit_var.set("—")
            self._conf_var.set("置信度 —")
            self._hint_var.set("未检测到数字")
            self._hint_label.configure(style="Hint.TLabel")
            self._show_top3_placeholder()
            return
        self._digit_var.set(str(result.digit))
        self._conf_var.set(f"置信度 {helpers.format_confidence(result.confidence)}")
        if result.confidence < infer.DEFAULT_REVIEW_THRESHOLD:  # 低置信度（<60%）提示
            self._hint_var.set(LOW_CONFIDENCE_MSG)
            self._hint_label.configure(style="Warn.TLabel")
        else:
            self._hint_var.set("")
            self._hint_label.configure(style="Hint.TLabel")
        self._render_top3(result.top3)

    def _clear_top3(self) -> None:
        """清空 Top-3 列表控件。"""
        for child in self._top3_box.winfo_children():
            child.destroy()
        self._top3_rows.clear()

    def _show_top3_placeholder(self) -> None:
        """Top-3 为空时显示占位提示。"""
        self._clear_top3()
        ttk.Label(self._top3_box, text="暂无识别结果", style="Muted.TLabel").pack(anchor="w", pady=(self._px(6), 0))

    def _render_top3(self, top3: list[tuple[int, float]]) -> None:
        """渲染 Top-3 候选：数字 + 自绘概率条 + 百分比，第一名高亮。"""
        card_bg = COLORS["card"]
        family = self._family
        bar_w = self._bar_width
        bar_h = self._px(14)
        top_y, bottom_y = self._px(2), self._px(12)
        for rank, (digit, prob) in enumerate(list(top3)[:3]):
            row = ttk.Frame(self._top3_box, style="Card.TFrame")
            row.pack(fill="x", pady=self._px(2))
            is_top = rank == 0
            color = COLORS["accent"] if is_top else COLORS["text"]
            tk.Label(
                row, text=str(digit), width=2, bg=card_bg, fg=color,
                font=(family, 12, "bold" if is_top else "normal"), anchor="center",
            ).pack(side="left")
            bar = tk.Canvas(row, width=bar_w, height=bar_h, bg=card_bg, highlightthickness=0, bd=0)
            bar.pack(side="left", padx=self._pads(6, 8))
            bar.create_rectangle(0, top_y, bar_w, bottom_y, fill=COLORS["bar_bg"], outline="", width=0)
            clamped = min(max(float(prob), 0.0), 1.0)
            filled = int(round(bar_w * clamped))
            if filled > 0:
                bar.create_rectangle(
                    0, top_y, filled, bottom_y,
                    fill=COLORS["accent"] if is_top else COLORS["bar_other"], outline="", width=0,
                )
            tk.Label(
                row, text=helpers.format_confidence(prob), width=7, anchor="e", bg=card_bg, fg=color,
                font=(family, 10, "bold" if is_top else "normal"),
            ).pack(side="left")
            self._top3_rows.append(row)

    def _update_steps_panel(self, steps: list[helpers.StepThumb]) -> None:
        """重建预处理步骤缩略图网格（最多 6 张，单行 6 列）。steps 为 (短标题, 缩略图 PIL 图) 列表。"""
        for child in self._steps_box.winfo_children():
            child.destroy()
        self._step_photos.clear()
        if not steps:
            ttk.Label(self._steps_box, text="识别后显示预处理各步骤缩略图", style="Muted.TLabel").grid(
                row=0, column=0, columnspan=6, sticky="w", pady=self._px(10)
            )
            return
        for i, (title, pil_image) in enumerate(steps[:MAX_STEPS]):
            photo = ImageTk.PhotoImage(pil_image, master=self.root)
            self._step_photos.append(photo)  # 保持引用，防止缩略图被 GC
            cell = ttk.Frame(self._steps_box, style="Card.TFrame")
            cell.grid(row=0, column=i, padx=self._px(1), pady=self._px(2))
            label = ttk.Label(cell, image=photo, style="Card.TLabel")
            label.image = photo  # 双重保险：控件也持有引用
            label.pack()
            ttk.Label(cell, text=title, style="Caption.TLabel", anchor="center").pack(pady=(self._px(1), 0))

    def _show_error(self, message: str) -> None:
        """识别失败：结果面板复位，状态栏给出中文错误（不弹阻塞式对话框，不崩溃）。"""
        self._digit_var.set("—")
        self._conf_var.set("置信度 —")
        self._hint_var.set("识别失败，详见状态栏")
        self._hint_label.configure(style="Warn.TLabel")
        self._clear_top3()
        self._show_top3_placeholder()
        self._update_steps_panel([])
        self._status_var.set(f"识别失败：{message}")

    # ============================================================ 历史记录
    def _append_history(self, result: infer.PredictionResult) -> None:
        """成功识别（非空图）追加一条历史：序号自增，最新在前，最多保留 8 条。"""
        self._history_seq += 1
        entry = helpers.format_history_entry(
            self._history_seq, result.digit, result.confidence, result.mode, result.model_name
        )
        self._history_entries = helpers.trim_history([entry] + self._history_entries, HISTORY_LIMIT)
        for item in self._history_tree.get_children():
            self._history_tree.delete(item)
        for text in self._history_entries:
            self._history_tree.insert("", "end", values=(text,))

    # ============================================================ 关闭
    def on_close(self) -> None:
        """窗口关闭：取消所有 after 任务并销毁窗口（后台识别线程为 daemon，随进程退出）。"""
        self._cancel_debounce()
        if self._poll_id is not None:
            try:
                self.root.after_cancel(self._poll_id)
            except tk.TclError:
                pass
            self._poll_id = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# ============================================================ 入口
def run() -> int:
    """启动桌面 GUI：开启高 DPI 感知 → 创建 Tk 主窗口 → 进入事件循环。"""
    enable_dpi_awareness()
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


__all__ = ["App", "COLORS", "enable_dpi_awareness", "run", "ui_scale"]
