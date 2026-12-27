# 更新记录

## v1.1.0（2026-12-27）· ONNX 导出与 Windows 免安装 exe

- **ONNX 导出**：新增 `src/digitrec/onnx_export.py` 与 `scripts/export_onnx.py`，五模型导出为 `model.onnx`（1.0–2.7 MB），1000 张校验与 Keras 准确率一致、最大概率误差 < 1e-6
- **轻量推理后端**：`Predictor` 优先加载 `model.onnx`（ONNX Runtime CPU），缺失时回退 `model.keras`（TensorFlow）；`available_models` 兼容两种权重；`paths.py` 支持 PyInstaller 冻结模式（以 exe 所在目录为根）
- **exe 打包**：新增 `packaging/DigitRecognition.spec`、`scripts/build_exe.py`、`packaging/README.md`；PyInstaller onedir + ONNX Runtime，**不携带 TensorFlow**，`DigitRecognition.exe` 窗口程序无黑框
- **实机验证**：exe 启动即加载 `cnn · 99.6%`；鼠标手写 7 → 识别 7 / 99.99% / 134.6 ms，Top-3、预处理步骤、历史正常（`docs/report/assets/gui_exe_recognition.png`）
- **发布物**：`DigitRecognition-v1.1.0-win64.zip`（54 MB，解压即用，免 Python）与 `weights-v1.1.0.zip`（ONNX + Keras 权重、指标、报告）
- 依赖新增：`onnxruntime`、`tf2onnx`、`onnx`

## v1.0.0（2026-12-27）· Ultimate 决定版

2025 年 Python 程序设计课程实验《基于卷积神经网络的手写数字识别系统》的完整重做。

### 新增

- **数据管线**：MNIST 本地缓存校验、按类别分层划分（54000 / 6000 / 10000）、固定种子、轻量增强（±2px 平移、±10° 旋转）、`tf.data` 管道
- **预处理**：输入自动极性判断、Otsu 阈值、去孤立噪点、外接框裁剪、等比缩放 20×20、28×28 质心居中、归一化；输出 8 步可视化快照与 7 视图 TTA
- **五模型**：MLP（535,818） / LeNet-5（272,906） / 改进 CNN（437,034） / MiniVGG（305,578） / MiniResNet（698,282）
- **训练**：`train.py` 固定种子、早停、ReduceLROnPlateau、最优权重回滚、每轮日志、指标落盘
- **复杂度**：参数量、逐层 MACs/FLOPs、权重体积、CPU 单样本中位推理耗时
- **评估**：9 种压力变换、TTA、Top-3 集成、对比表（Markdown/JSON）与 4 张 200dpi 图表
- **推理**：`Predictor` 懒加载，支持 single / tta / ensemble，Top-1 / 置信度 / Top-3 / 耗时、空图检测与低置信度提示
- **GUI**：Tkinter 高 DPI 界面，画布（笔粗/撤销/重做/清空）、上传、自动识别、预处理缩略图、Top-3 概率条、历史、模型/模式切换、手写样本保存、后台线程
- **测试**：pytest 166 项（数据、预处理、模型、复杂度、训练冒烟、推理、评估、GUI helpers）
- **文档**：课程要求转录、架构、路线图、完整实验报告

### 实测结果

| 模型 | 测试准确率 | TTA | 参数量 | FLOPs | 推理耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 98.86% | 98.94% | 535,818 | 1.07 M | 2.808 ms |
| LeNet-5 | 99.04% | 99.18% | 272,906 | 2.55 M | 5.825 ms |
| CNN | **99.64%** | 99.65% | 437,034 | 58.55 M | 14.711 ms |
| MiniVGG | **99.65%** | 99.66% | 305,578 | 58.29 M | 11.503 ms |
| MiniResNet | 99.53% | 99.55% | 698,282 | 161.02 M | 24.611 ms |
| 集成（Top-3） | **99.68%** | — | — | — | — |

- 课程基本要求：CNN + MNIST、准确率 ≥ 99%、GUI 手绘/上传识别 —— 全部通过
- 决定版目标：CNN ≥ 99.5% —— 实测 99.64%
- 压力测试：旋转 ±15° / 平移 4px / 缩放 0.8–1.2 / 加粗 下卷积模型 96.7%–99.6%；变细 42%–48%；噪声 σ=0.2 为 10%–13%

### 已知限制

- 极细笔画与强高斯噪声下准确率显著下降（见报告 4.4）
- 仅支持单个数字；多位数切分、批量识别、ONNX/TFLite 导出与在线微调计划在 v1.1
