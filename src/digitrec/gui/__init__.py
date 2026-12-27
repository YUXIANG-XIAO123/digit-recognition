"""digitrec.gui：Tkinter 桌面界面包。

对外导出 :func:`run`（启动主窗口）与 :class:`App`（主窗口组件）。
为保持 ``digitrec.gui.helpers`` 等轻量模块可脱离 TensorFlow 快速导入（单测友好），
本文件采用延迟导入：只有真正调用 ``run`` 或访问 ``App`` 时才导入 ``app`` 模块。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # 仅供类型检查器 / IDE 补全，运行时不导入
    from .app import App as App


def run() -> int:
    """启动手写数字识别桌面 GUI，返回退出码（延迟导入 app，避免导入 helpers 时加载 TensorFlow）。"""
    from .app import run as _run

    return _run()


def __getattr__(name: str) -> Any:
    """按需导出 ``App``（PEP 562 模块级 __getattr__）。"""
    if name == "App":
        from .app import App

        return App
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["App", "run"]
