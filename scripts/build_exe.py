"""一键构建 Windows 可执行程序（PyInstaller + ONNX Runtime，无需在 exe 中携带 TensorFlow）。

流程：
1. 确保 ``artifacts/<model>/model.onnx`` 存在（缺失时自动用 tf2onnx 导出并校验）；
2. 调用 PyInstaller 按 ``packaging/DigitRecognition.spec`` 生成 ``dist/DigitRecognition/``；
3. 把轻量 ONNX 权重与指标复制到 ``dist/DigitRecognition/artifacts/``（与 exe 同级，供程序加载）；
4. 可选打成 zip：``dist/DigitRecognition-v1.0.0-win64.zip``。

用法：
    python scripts/build_exe.py              # 构建（已有 onnx 则复用）
    python scripts/build_exe.py --force-onnx # 重新导出 onnx
    python scripts/build_exe.py --no-zip     # 不压缩
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DIST_DIR = PROJECT_ROOT / "dist"
APP_NAME = "DigitRecognition"
APP_DIR = DIST_DIR / APP_NAME


def ensure_onnx(force: bool = False) -> None:
    """确保每个已训练模型都有 model.onnx（缺失或 force 时调用 onnx_export 导出）。"""
    from digitrec import config, paths

    missing = [
        name
        for name in config.MODEL_NAMES
        if (paths.ARTIFACTS_DIR / name / "model.keras").is_file()
        and (force or not (paths.ARTIFACTS_DIR / name / "model.onnx").is_file())
    ]
    if not missing:
        return
    from digitrec.onnx_export import export_available

    print(f"[build] 导出 ONNX：{', '.join(missing)}")
    for meta in export_available(names=missing, force=force, verify_samples=500):
        if not meta.get("skipped"):
            print(f"[build]   {meta['model']}: {meta['onnx_size'] / 1024 / 1024:.2f} MB, maxdiff={meta.get('max_abs_diff', 0):.2e}")


def run_pyinstaller() -> None:
    """调用 PyInstaller 执行 spec 文件。"""
    spec = PROJECT_ROOT / "packaging" / "DigitRecognition.spec"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(PROJECT_ROOT / "build" / "pyinstaller"),
        str(spec),
    ]
    print("[build] 运行:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def copy_artifacts() -> None:
    """把 ONNX 权重与指标复制到 exe 同级目录 artifacts/（不复制 .keras，控制体积）。"""
    from digitrec import config, paths

    target_root = APP_DIR / "artifacts"
    for name in config.MODEL_NAMES:
        src = paths.ARTIFACTS_DIR / name
        if not (src / "model.onnx").is_file():
            continue
        dst = target_root / name
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("model.onnx", "metrics.json", "onnx_meta.json"):
            if (src / fn).is_file():
                shutil.copy2(src / fn, dst / fn)
    print(f"[build] 权重已复制到 {target_root}")


def zip_dist(version: str = "1.1.0") -> Path:
    """把 dist/DigitRecognition 打成 zip（供 GitHub Release 上传）。"""
    zip_path = DIST_DIR / f"DigitRecognition-v{version}-win64.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in APP_DIR.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(DIST_DIR))
    return zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 DigitRecognition.exe（ONNX Runtime 版本）")
    parser.add_argument("--force-onnx", action="store_true", help="强制重新导出 model.onnx")
    parser.add_argument("--no-zip", action="store_true", help="不生成发布 zip")
    parser.add_argument("--version", default="1.1.0", help="zip 文件名中的版本号")
    args = parser.parse_args(argv)

    ensure_onnx(force=args.force_onnx)
    run_pyinstaller()
    copy_artifacts()

    exe_path = APP_DIR / f"{APP_NAME}.exe"
    if not exe_path.is_file():
        print(f"[build] 错误：未找到 {exe_path}")
        return 1
    total = sum(p.stat().st_size for p in APP_DIR.rglob("*") if p.is_file())
    print(f"[build] 完成：{exe_path}（{exe_path.stat().st_size / 1024 / 1024:.2f} MB），目录合计 {total / 1024 / 1024:.1f} MB")
    if not args.no_zip:
        zp = zip_dist(args.version)
        print(f"[build] 发布包：{zp}（{zp.stat().st_size / 1024 / 1024:.1f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
