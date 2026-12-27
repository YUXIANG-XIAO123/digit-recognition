"""推理封装：加载训练产物，把手绘 / 上传图片识别为数字，并给出置信度、Top-3 与耗时。

三种推理模式（见 ``MODES``）：
- ``single``   ：单个模型直接前向，速度最快；
- ``tta``      ：同一模型对 7 个小幅扰动视图（±1px 平移、±8° 旋转，见 ``preprocess.make_tta_views``）
  分别推理后平均概率（测试时增强）；
- ``ensemble`` ：按测试集准确率（``metrics.json`` 的 ``test_accuracy``）降序取前 3 个可用模型做软投票（平均概率），
  缺少指标的模型排在最后，同分按 ``config.MODEL_NAMES`` 顺序；可用模型不足 3 个时使用现有的。

典型用法（GUI / 脚本）::

    from digitrec.infer import Predictor
    predictor = Predictor("cnn")                                  # 构造时不加载模型（懒加载）
    result = predictor.predict(pil_image, mode="single")          # 也可传 numpy 数组
    print(result.digit, result.confidence, result.top3, result.elapsed_ms)

约定：
- 权重路径统一为 ``artifacts/<model>/model.onnx`` 或 ``model.keras``（优先 ONNX，ONNX Runtime 轻量推理；
  缺失时回退 TensorFlow/Keras），由 ``paths.ARTIFACTS_DIR`` 推导，不硬编码绝对路径；
- 空图（未检测到笔画）直接返回空结果（``digit=-1``、``probabilities`` 全 0），不加载任何模型；
- 本模块顶层导入 TensorFlow/Keras（推理本来就需要它），但 ``digitrec/__init__.py`` 不导入本模块，
  因此 ``digitrec.config`` / ``preprocess`` 等轻量模块仍可脱离 TensorFlow 使用。
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import config, paths, preprocess
from .preprocess import ImageInput

# 三种推理模式（GUI 下拉框 / 命令行参数的可选值）
MODES = ("single", "tta", "ensemble")

ENSEMBLE_TOP_K = 3  # 集成模式最多使用的模型数（软投票平均概率）
MODEL_FILENAME = "model.keras"  # Keras 权重文件名（artifacts/<model>/model.keras）
ONNX_FILENAME = "model.onnx"  # ONNX 权重文件名（artifacts/<model>/model.onnx，优先使用）
METRICS_FILENAME = "metrics.json"  # 单个模型的测试指标文件名（含 test_accuracy）
DEFAULT_REVIEW_THRESHOLD = 0.6  # 置信度低于该值时 GUI 可提示“可能不是数字”


# ============================================================ 结果数据结构
@dataclass
class PredictionResult:
    """单次识别的结果。

    属性
    ----
    model_name : 实际参与推理的模型名；集成模式为 ``"ensemble(cnn+minivgg+mlp)"`` 形式；
        空图时未加载任何模型，填 ``Predictor.model_name``。
    mode : 本次使用的推理模式（``MODES`` 之一）。
    digit : Top-1 数字（0..9）；空图为 -1。
    confidence : Top-1 概率（0..1）；空图为 0.0。
    probabilities : shape (10,)、float32 的完整概率分布；空图为全 0。
    top3 : 按概率降序的前 3 个 ``(数字, 概率)``；空图为空列表。
    elapsed_ms : 本次识别耗时（毫秒，从预处理开始到概率算完）；空图仅为预处理耗时。
    is_empty : 是否为空白图（未检测到有效笔画）。
    """

    model_name: str
    mode: str
    digit: int
    confidence: float
    probabilities: np.ndarray
    top3: list[tuple[int, float]] = field(default_factory=list)
    elapsed_ms: float = 0.0
    is_empty: bool = False

    def top_digit(self) -> int:
        """返回 Top-1 数字（空图为 -1），供界面直接取用。"""
        return self.digit

    def is_low_confidence(self, threshold: float = DEFAULT_REVIEW_THRESHOLD) -> bool:
        """置信度是否低于 ``threshold``（空图恒为 True），用于 GUI 的“可能不是数字”提示。"""
        return self.is_empty or self.confidence < float(threshold)


# ============================================================ 内部小工具
def _check_mode(mode: str) -> str:
    """校验推理模式并返回它；非法值抛 ValueError 并列出可选值。"""
    if mode not in MODES:
        raise ValueError(f"不支持的推理模式 {mode!r}，可选值：{'、'.join(MODES)}")
    return mode


def _check_model_name(name: str) -> str:
    """校验模型名格式（非空字符串、不含路径分隔符，避免越出 artifacts 目录）；不要求已注册。"""
    if not isinstance(name, str) or not name or name in (".", "..") or any(ch in name for ch in "/\\"):
        raise ValueError(f"非法的模型名 {name!r}：应为不含路径分隔符的非空字符串")
    return name


def _resolve_dir(models_dir: Path | str | None) -> Path:
    """产物根目录：显式传入优先，否则实时读取 ``paths.ARTIFACTS_DIR``（便于测试替换）。"""
    return Path(models_dir) if models_dir is not None else paths.ARTIFACTS_DIR


def _elapsed_ms(start: float) -> float:
    """从 ``start``（perf_counter 起点）到现在的毫秒数，保留 2 位小数。"""
    return round((time.perf_counter() - start) * 1000.0, 2)


def _remedy_command(name: str) -> str:
    """权重缺失 / 损坏时给用户的补救命令。"""
    return f"python -m digitrec.train --model {name}"


# ============================================================ 产物发现
def model_files_exist(models_dir: Path, name: str) -> bool:
    """判断 ``artifacts/<name>/`` 下是否存在可用的 model.onnx 或 model.keras。"""
    folder = models_dir / name
    return (folder / ONNX_FILENAME).is_file() or (folder / MODEL_FILENAME).is_file()


def available_models(models_dir: Path | str | None = None) -> list[str]:
    """列出已有权重文件（model.onnx 或 model.keras）的模型名（按 ``config.MODEL_NAMES`` 顺序）。"""
    root = _resolve_dir(models_dir)
    return [name for name in config.MODEL_NAMES if model_files_exist(root, name)]


def model_accuracy(name: str, models_dir: Path | str | None = None) -> float | None:
    """读取 ``artifacts/<name>/metrics.json`` 中的 ``test_accuracy``；缺失、未注册或格式错误返回 None。"""
    if not isinstance(name, str) or name not in config.MODEL_NAMES:
        return None
    metrics_path = _resolve_dir(models_dir) / name / METRICS_FILENAME
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        accuracy = payload["test_accuracy"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)):
        return None
    accuracy = float(accuracy)
    return accuracy if math.isfinite(accuracy) else None


# ============================================================ ONNX 推理包装
class _OnnxModel:
    """ONNX Runtime 推理包装：与 Keras 模型同样接受 ``(N,28,28,1)`` float32，返回 ``(N,10)`` 概率。

    打包 exe 时不需要携带庞大的 TensorFlow 运行时，只需 onnxruntime + 单个 .onnx 权重。
    """

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort  # 惰性导入：源码环境未安装 onnxruntime 时仍可用 Keras 权重

        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def predict_proba(self, arr: np.ndarray) -> np.ndarray:
        """输入 ``(N,28,28,1)`` float32，返回 ``(N,10)`` float32 概率。"""
        data = np.ascontiguousarray(arr, dtype=np.float32)
        outputs = self._session.run(None, {self._input_name: data})
        return np.asarray(outputs[0], dtype=np.float32)


# ============================================================ 推理器
class Predictor:
    """推理器：按需懒加载 ``artifacts/<model>/model.keras`` 并缓存，供多次识别复用。

    构造时不触碰磁盘、不加载模型；首次 ``predict`` 时才加载所需权重并记入 ``self._models``。
    """

    def __init__(
        self,
        model_name: str = config.DEFAULT_MODEL,
        default_mode: str = "single",
        models_dir: Path | str | None = None,
    ) -> None:
        """
        参数
        ----
        model_name : ``single`` / ``tta`` 模式使用的模型名（默认 ``config.DEFAULT_MODEL``，即 cnn）；
            权重是否存在延迟到首次识别时检查（缺失时报 FileNotFoundError 并给出补救命令）。
        default_mode : 默认推理模式，必须是 ``MODES`` 之一，否则抛 ValueError。
        models_dir : 产物根目录；None 时使用 ``paths.ARTIFACTS_DIR``（每次调用时实时读取）。
        """
        self.model_name = _check_model_name(model_name)
        self.default_mode = _check_mode(default_mode)
        self._models_dir: Path | None = Path(models_dir) if models_dir is not None else None
        self._models: dict[str, Any] = {}  # 模型名 → 已加载的模型（_OnnxModel 或 keras.Model，懒加载缓存）

    @property
    def models_dir(self) -> Path:
        """产物根目录（未显式传入时实时取 ``paths.ARTIFACTS_DIR``）。"""
        return _resolve_dir(self._models_dir)

    # -------------------------------------------------------- 模型加载
    def _load_model(self, name: str) -> Any:
        """加载并缓存模型：优先 ``model.onnx``（ONNX Runtime），否则 ``model.keras``（TensorFlow/Keras）。

        缺失 / 损坏时抛带中文提示与补救命令的异常。
        """
        _check_model_name(name)
        cached = self._models.get(name)
        if cached is not None:
            return cached
        folder = self.models_dir / name
        onnx_path = folder / ONNX_FILENAME
        keras_path = folder / MODEL_FILENAME
        remedy = f"请先运行 `{_remedy_command(name)}` 重新训练生成，或运行导出脚本生成 model.onnx"
        if onnx_path.is_file():
            try:
                model: Any = _OnnxModel(onnx_path)
            except Exception as exc:  # 文件损坏、onnxruntime 未安装等统一转成中文 RuntimeError
                raise RuntimeError(f"加载模型失败（ONNX）：{onnx_path}（{type(exc).__name__}: {exc}）。{remedy}") from exc
        elif keras_path.is_file():
            try:
                # 惰性导入 TensorFlow：ONNX 模式下打包/运行都不需要 TensorFlow
                from tensorflow import keras

                # compile=False：推理不需要优化器 / 损失等训练状态，也避免旧版本优化器配置无法反序列化
                model = keras.models.load_model(str(keras_path), compile=False)
            except Exception as exc:
                raise RuntimeError(f"加载模型失败：{keras_path}（{type(exc).__name__}: {exc}）。{remedy}") from exc
        else:
            raise FileNotFoundError(
                f"未找到模型权重：{folder}（期望 model.onnx 或 {MODEL_FILENAME}）。{remedy}"
            )
        self._models[name] = model
        return model

    # -------------------------------------------------------- 概率计算
    def _predict_probs(self, model: Any, x28: np.ndarray) -> np.ndarray:
        """对单张输入前向一次，返回 ``(10,)`` float32 概率；``x28`` 可为 (28,28) 或 (28,28,1)。"""
        arr = np.asarray(x28, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :, np.newaxis]
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[np.newaxis, :, :, :]
        size = config.IMAGE_SIZE
        if arr.shape != (1, size, size, 1):
            raise ValueError(f"模型输入形状应为 ({size}, {size}) 或 ({size}, {size}, 1)，实际为 {np.shape(x28)}")
        if isinstance(model, _OnnxModel):
            probs = np.asarray(model.predict_proba(arr), dtype=np.float32)[0]
        else:
            outputs = model(arr, training=False)
            probs = np.asarray(outputs.numpy() if hasattr(outputs, "numpy") else outputs, dtype=np.float32)[0]
        probs = np.ascontiguousarray(probs.reshape(-1), dtype=np.float32)
        if probs.shape != (config.NUM_CLASSES,) or not np.isfinite(probs).all():
            raise RuntimeError(f"模型输出异常：期望 {config.NUM_CLASSES} 类有限概率，实际形状 {probs.shape}")
        return probs

    def _probs_tta(self, model: Any, x28: np.ndarray) -> np.ndarray:
        """TTA：对 ``make_tta_views`` 生成的 7 个视图逐视图推理，返回平均概率 ``(10,)`` float32。"""
        views = preprocess.make_tta_views(x28)
        stacked = np.stack([self._predict_probs(model, view) for view in views], axis=0)
        return stacked.mean(axis=0, dtype=np.float32)

    def ensemble_models(self) -> list[str]:
        """选出集成模式使用的模型名：按 test_accuracy 降序前 3 个（无指标排最后，同分按注册顺序）。

        没有任何可用权重时抛 FileNotFoundError（带中文提示与补救命令）。
        """
        names = available_models(self.models_dir)
        if not names:
            raise FileNotFoundError(
                f"没有可用的模型权重（目录：{self.models_dir}）。请先运行 `{_remedy_command(config.DEFAULT_MODEL)}` 训练生成"
            )
        accuracies = {name: model_accuracy(name, self.models_dir) for name in names}
        # sorted 稳定：names 本身按 MODEL_NAMES 顺序排列，同分时自然保持注册顺序
        ranked = sorted(names, key=lambda n: (accuracies[n] is None, -(accuracies[n] or 0.0)))
        return ranked[:ENSEMBLE_TOP_K]

    def _infer(self, x28: np.ndarray, mode: str) -> tuple[str, np.ndarray]:
        """按模式算出概率分布，返回 ``(结果中的 model_name 标签, (10,) float32 概率)``。"""
        if mode == "ensemble":
            names = self.ensemble_models()
            probs = [self._predict_probs(self._load_model(name), x28) for name in names]
            return "ensemble(" + "+".join(names) + ")", np.mean(probs, axis=0, dtype=np.float32)
        model = self._load_model(self.model_name)
        probs = self._probs_tta(model, x28) if mode == "tta" else self._predict_probs(model, x28)
        return self.model_name, probs

    # -------------------------------------------------------- 对外接口
    def predict(self, image: ImageInput, mode: str | None = None) -> PredictionResult:
        """识别单张图片（PIL.Image 或 numpy 数组），返回完整的 :class:`PredictionResult`。

        ``mode`` 为 None 时用 ``self.default_mode``；非法值抛 ValueError。
        耗时 ``elapsed_ms`` 含预处理与概率计算全过程；空图不加载模型，直接返回空结果。
        """
        chosen = _check_mode(self.default_mode if mode is None else mode)
        start = time.perf_counter()
        prepared = preprocess.preprocess_detailed(image)
        if prepared.is_empty:  # 空图：不加载模型，直接返回空结果（model_name / mode 照填）
            return PredictionResult(
                model_name=self.model_name,
                mode=chosen,
                digit=-1,
                confidence=0.0,
                probabilities=np.zeros(config.NUM_CLASSES, dtype=np.float32),
                top3=[],
                elapsed_ms=_elapsed_ms(start),
                is_empty=True,
            )
        label, probs = self._infer(prepared.image, chosen)
        elapsed_ms = _elapsed_ms(start)
        probs = np.ascontiguousarray(probs, dtype=np.float32).reshape(-1)
        digit = int(np.argmax(probs))
        order = np.argsort(-probs, kind="stable")[:3]  # 降序；同概率时数字小的在前
        return PredictionResult(
            model_name=label,
            mode=chosen,
            digit=digit,
            confidence=float(probs[digit]),
            probabilities=probs,
            top3=[(int(idx), float(probs[idx])) for idx in order],
            elapsed_ms=elapsed_ms,
            is_empty=False,
        )

    def predict_batch(self, images: Sequence[ImageInput], mode: str | None = None) -> list[PredictionResult]:
        """顺序识别多张图片（批量识别 / 导出 CSV 用）；空图与普通图各占一条结果。"""
        chosen = _check_mode(self.default_mode if mode is None else mode)
        return [self.predict(image, mode=chosen) for image in images]


# ============================================================ 模块级便捷函数
def predict(image: ImageInput, model_name: str = config.DEFAULT_MODEL, mode: str = "single") -> PredictionResult:
    """一次性识别单张图片（每次新建 Predictor，适合脚本 / 命令行；GUI 请复用同一个 Predictor）。"""
    return Predictor(model_name=model_name, default_mode=mode).predict(image)


__all__ = [
    "MODES",
    "PredictionResult",
    "Predictor",
    "available_models",
    "model_accuracy",
    "predict",
]
