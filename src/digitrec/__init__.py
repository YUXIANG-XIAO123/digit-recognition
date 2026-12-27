"""digitrec：基于 CNN 的手写数字识别核心包。

只暴露版本号，不在导入包时加载 TensorFlow 等重依赖，
保证 GUI 与单元测试可以快速导入本包下的轻量模块（如 preprocess、config、paths）。
"""

__version__ = "0.1.0"
