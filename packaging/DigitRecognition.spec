# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：Windows 桌面 GUI（ONNX Runtime 推理，不携带 TensorFlow）。

用法（在仓库根目录）：
    python -m PyInstaller --noconfirm --clean packaging\DigitRecognition.spec

产物：dist/DigitRecognition/DigitRecognition.exe（窗口程序）+ _internal/
权重不嵌入 exe，由 scripts/build_exe.py 复制到 dist/DigitRecognition/artifacts/<model>/，
首次运行 exe 时会从同级 artifacts/ 懒加载 model.onnx。
"""
from pathlib import Path

PROJECT_ROOT = Path(SPECPATH).parent  # SPECPATH 为 packaging/ 目录
SRC_DIR = PROJECT_ROOT / "src"

a = Analysis(
    [str(PROJECT_ROOT / "scripts" / "run_gui.py")],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=[],
    hiddenimports=[
        "PIL._tkinter_finder",
        "onnxruntime",
        "onnxruntime.capi._pybind_state",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # 排除不需要的重量级依赖：GUI 运行时只依赖标准库 + tkinter + Pillow + NumPy + onnxruntime
    excludes=[
        "tensorflow",
        "keras",
        "tf2onnx",
        "onnx",
        "torch",
        "torchvision",
        "matplotlib",
        "pandas",
        "seaborn",
        "scipy",
        "cv2",
        "sklearn",
        "sympy",
        "h5py",
        "psutil",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "PyQt5",
        "PySide6",
        "wx",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DigitRecognition",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # 窗口程序，不弹黑色控制台
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="DigitRecognition",
)
