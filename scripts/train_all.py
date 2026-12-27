"""顺序训练多个模型并打印汇总：适合一条命令跑完五模型对比实验。

用法：
    python scripts/train_all.py                                      # 顺序训练全部 5 个模型（默认 10 epochs）
    python scripts/train_all.py --models cnn,minivgg --epochs 30     # 只训练指定模型，跑更久以达到 99.5%
    python scripts/train_all.py --models mlp --epochs 1 --force      # 冒烟 / 强制重训

行为：
- 逐个模型调用 ``digitrec.train.train_model``（同一套超参、划分与测试评估）；
- 单个模型失败不中断其余模型，最后汇总成功 / 失败、test_acc、参数量、epochs 与耗时；
- 产物写入 ``artifacts/<model>/``，输出中只出现相对仓库根的路径，不打印本机绝对路径；
- 直接 ``python scripts/train_all.py`` 运行即可（脚本自动把 ``src`` 加入 ``sys.path``）。
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

# 允许直接 `python scripts/train_all.py` 运行：把 src 加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from digitrec import config, train  # noqa: E402


def _parse_models(text: str) -> list[str]:
    """解析 ``--models cnn,minivgg``：逗号分隔、去空白、去重保序，并校验模型名合法。"""
    names = [part.strip() for part in text.split(",") if part.strip()]
    if not names:
        raise argparse.ArgumentTypeError("--models 不能为空，例如 --models cnn,minivgg")
    unknown = [name for name in names if name not in config.MODEL_NAMES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"未知模型：{', '.join(unknown)}；可选值：{', '.join(config.MODEL_NAMES)}"
        )
    ordered: list[str] = []
    for name in names:
        if name not in ordered:
            ordered.append(name)
    return ordered


def _print_summary(results: list[dict], total_elapsed: float) -> None:
    """打印训练汇总表：每个模型的成败、test_acc、参数量、epochs、耗时与产物路径。"""
    print("=" * 88)
    print(f"训练汇总（共 {len(results)} 个模型，总耗时 {total_elapsed:.1f}s，完成于 {datetime.now().isoformat(timespec='seconds')}）")
    print("-" * 88)
    print(f"{'模型':<12}{'状态':<6}{'test_acc':>10}{'params':>12}{'epochs':>9}{'耗时(s)':>10}  产物 / 错误")
    for item in results:
        name = item["model"]
        if item["ok"]:
            m = item["metrics"]
            epochs_text = f"{m['epochs_run']}/{m['epochs_requested']}"
            print(
                f"{name:<12}{'成功':<6}{m['test_accuracy']:>10.4f}{m['params_total']:>12,}"
                f"{epochs_text:>9}{item['elapsed_s']:>10.1f}  {m['saved_model_path']}"
            )
        else:
            print(f"{name:<12}{'失败':<6}{'-':>10}{'-':>12}{'-':>9}{item['elapsed_s']:>10.1f}  {item['error']}")
    succeeded = sum(1 for item in results if item["ok"])
    print("-" * 88)
    print(f"成功 {succeeded}/{len(results)}，失败 {len(results) - succeeded}")
    print("=" * 88)


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：全部模型成功返回 0，否则返回 1。"""
    parser = argparse.ArgumentParser(
        prog="python scripts/train_all.py",
        description="顺序训练多个手写数字识别模型（单个失败继续），最后汇总 test_acc / 参数量 / 耗时",
    )
    parser.add_argument(
        "--models",
        type=_parse_models,
        default=None,
        help="逗号分隔的模型名，默认全部：" + ",".join(config.MODEL_NAMES),
    )
    parser.add_argument(
        "--epochs", type=int, default=config.DEFAULT_EPOCHS, help=f"最大训练轮数（默认 {config.DEFAULT_EPOCHS}）"
    )
    parser.add_argument(
        "--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE, help=f"批大小（默认 {config.DEFAULT_BATCH_SIZE}）"
    )
    parser.add_argument("--seed", type=int, default=config.SEED, help=f"随机种子（默认 {config.SEED}）")
    parser.add_argument("--lr", type=float, default=train.DEFAULT_LR, help=f"Adam 初始学习率（默认 {train.DEFAULT_LR:g}）")
    parser.add_argument("--no-augment", action="store_true", help="关闭随机平移/旋转数据增强")
    parser.add_argument("--patience", type=int, default=3, help="早停耐心轮数（默认 3）")
    parser.add_argument("--force", action="store_true", help="忽略已有产物，强制重新训练")
    args = parser.parse_args(argv)

    models: list[str] = args.models if args.models else list(config.MODEL_NAMES)
    results: list[dict] = []
    t_all = time.perf_counter()

    for index, name in enumerate(models, start=1):
        print("=" * 88)
        print(f"[{index}/{len(models)}] 开始训练模型：{name}")
        print("=" * 88)
        t0 = time.perf_counter()
        try:
            metrics = train.train_model(
                model_name=name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                lr=args.lr,
                augment=not args.no_augment,
                patience=args.patience,
                force=args.force,
            )
            elapsed = time.perf_counter() - t0
            results.append({"model": name, "ok": True, "metrics": metrics, "elapsed_s": round(elapsed, 2)})
            print(
                f"[摘要] {name}: test_acc={metrics['test_accuracy']:.4f} params={metrics['params_total']:,} "
                f"epochs={metrics['epochs_run']}/{metrics['epochs_requested']} 用时={elapsed:.1f}s"
            )
        except Exception as exc:  # 单个模型失败不阻塞其余模型，记录后继续
            elapsed = time.perf_counter() - t0
            error = f"{type(exc).__name__}: {exc}"
            results.append({"model": name, "ok": False, "error": error, "elapsed_s": round(elapsed, 2)})
            print(f"[失败] {name}: {error}", file=sys.stderr)

    _print_summary(results, time.perf_counter() - t_all)
    return 0 if all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
