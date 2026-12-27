"""把已训练的 Keras 模型导出为 ONNX（供 ONNX Runtime 轻量推理 / 打包 exe）。

用法：
    python scripts/export_onnx.py                       # 导出全部已有模型的 model.onnx，并校验 1000 张
    python scripts/export_onnx.py --models cnn,minivgg  # 只导出指定模型
    python scripts/export_onnx.py --force               # 覆盖已有 model.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from digitrec import config
    from digitrec.onnx_export import export_available

    parser = argparse.ArgumentParser(description="导出 Keras 模型为 ONNX 并校验数值一致性")
    parser.add_argument("--models", default="", help="逗号分隔的模型名，默认导出所有已训练模型")
    parser.add_argument("--opset", type=int, default=15, help="ONNX opset 版本（默认 15）")
    parser.add_argument("--verify-samples", type=int, default=1000, help="校验用的测试样本数（0 表示跳过）")
    parser.add_argument("--force", action="store_true", help="覆盖已有 model.onnx")
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.models.split(",") if n.strip()] or None
    if names:
        bad = [n for n in names if n not in config.MODEL_NAMES]
        if bad:
            parser.error(f"未知模型：{', '.join(bad)}；可选：{', '.join(config.MODEL_NAMES)}")

    results = export_available(
        names=names,
        opset=args.opset,
        verify_samples=args.verify_samples,
        force=args.force,
    )
    for meta in results:
        if meta.get("skipped"):
            print(f"[skip] {meta['model']}: 已存在 model.onnx（--force 可重新导出）")
            continue
        size_mb = meta["onnx_size"] / 1024 / 1024
        line = f"[ok] {meta['model']}: {size_mb:.2f} MB, 导出 {meta['export_seconds']}s"
        if args.verify_samples > 0:
            line += (
                f", 校验 {args.verify_samples} 张: keras={meta['subset_accuracy_keras']:.4f}"
                f" onnx={meta['subset_accuracy_onnx']:.4f} maxdiff={meta['max_abs_diff']:.2e}"
                f" ({meta['onnx_ms_per_sample_batch']} ms/张)"
            )
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
