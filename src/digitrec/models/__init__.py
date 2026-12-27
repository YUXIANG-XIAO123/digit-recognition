"""模型子包：统一导出模型工厂接口与元信息（模型结构定义在各模型文件中）。

用法::

    from digitrec.models import build_model, get_model_info
    model = build_model("cnn")       # 未编译的 keras.Model
    info = get_model_info("cnn")     # {"display_name": ..., "description": ..., "role": ...}
"""
from .registry import MODEL_BUILDERS, MODEL_INFO, build_model, get_model_info

__all__ = ["MODEL_BUILDERS", "MODEL_INFO", "build_model", "get_model_info"]
