# digit-recognition

基于卷积神经网络的手写数字识别系统（Python + TensorFlow/Keras + Tkinter）。2025 年 Python 程序设计课程实验的 **Ultimate 决定版** 重做：满足课程全部基本要求，并完成进阶的多模型准确率对比与计算复杂度分析。

![GUI 运行截图](docs/report/assets/gui_recognition.png)

## 亮点

- **准确率达标并有实测证据**：CNN 测试集 **99.64%**，MiniVGG **99.65%**，MiniResNet 99.53%；课程要求 ≥ 99%，决定版目标 ≥ 99.5%
- **五模型对比**：MLP / LeNet-5 / CNN / MiniVGG / MiniResNet 统一数据划分、超参与评估
- **计算复杂度分析**：参数量、MACs/FLOPs、权重体积、CPU 单样本推理耗时
- **完整预处理**：自动极性判断（白底/黑底均可）→ Otsu 阈值 → 去噪 → 裁剪 → 20×20 → 28×28 质心居中
- **桌面 GUI**：手写画布（笔粗 / 撤销 / 重做 / 清空）、上传图片、自动识别、预处理步骤缩略图、Top-3 概率条、历史记录、模型/模式切换、高 DPI 适配
- **推理模式**：单模型 / TTA（7 视图平均）/ Top-3 集成（99.68%）
- **ONNX 导出与免安装 exe**：五模型导出 ONNX（与 Keras 误差 < 1e-6），PyInstaller 打包 `DigitRecognition.exe`（免 Python、免 TensorFlow，目录 126 MB / zip 54 MB）
- **工程化**：固定随机种子可复现、早停与最优权重回滚、pytest 166 项测试、离线运行、压力测试与自动报告

## 下载即用（Windows x64）

到 [Releases](https://github.com/YUXIANG-XIAO123/digit-recognition/releases) 下载 `DigitRecognition-v1.1.0-win64.zip`，解压后双击 `DigitRecognition.exe` 即可使用（无需安装 Python / TensorFlow；`artifacts/` 已随包放在 exe 同级）。

![exe 实机识别截图](docs/report/assets/gui_exe_recognition.png)

## 实验结果速览（MNIST 测试集 10,000 张，seed=42，15 epochs）

| 模型 | 测试准确率 | TTA 准确率 | 参数量 | FLOPs | 推理耗时 | 权重体积 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 98.86% | 98.94% | 535,818 | 1.07 M | 2.81 ms | 2.04 MB |
| LeNet-5 | 99.04% | 99.18% | 272,906 | 2.55 M | 5.83 ms | 1.04 MB |
| **CNN（默认主模型）** | **99.64%** | 99.65% | 437,034 | 58.55 M | 14.71 ms | 1.67 MB |
| **MiniVGG** | **99.65%** | 99.66% | 305,578 | 58.29 M | 11.50 ms | 1.17 MB |
| MiniResNet | 99.53% | 99.55% | 698,282 | 161.02 M | 24.61 ms | 2.66 MB |
| 集成（MiniVGG+CNN+MiniResNet） | **99.68%** | — | — | — | — | — |

完整表格、9 种压力变换结果与图表见 `artifacts/reports/comparison.md`；实验报告见 [`docs/report/实验报告.md`](docs/report/实验报告.md)。

## 环境与安装

- Python 3.13
- 依赖见 `requirements.txt`（TensorFlow 2.20 / Keras 3.11 / NumPy / Pillow / Matplotlib / Seaborn / Pandas / pytest）
- GUI 使用标准库 `tkinter`，无需额外安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 准备数据

```bash
python scripts/prepare_data.py          # 复制/校验本地 MNIST 缓存（data/mnist.npz）
```

若本机没有缓存，会通过 Keras 下载；已有 `data/mnist.npz` 时完全离线可用。脚本会打印数据形状、各类样本数、分层验证集大小与像素统计。

### 2. 启动 GUI

```bash
python scripts/run_gui.py               # 等价于 PYTHONPATH=src python -m digitrec.gui
```

启动后：

- 在左侧画布手写数字，松开鼠标自动识别（也可点「识别」或按 `Ctrl+Enter`）
- 可调节笔粗、撤销/重做/清空、上传本地图片（`png/jpg/jpeg/bmp`）
- 右侧显示识别数字、置信度、Top-3 概率条、预处理 6 个步骤缩略图、最近 8 条历史
- 右上下拉可切换模型（`模型名 · 测试准确率`）与模式（单模型 / TTA 多视图 / 集成 Top-3）
- 「保存样本」把当前手写结果按 0–9 标签保存到 `data/user_samples/<label>/`

> 权重默认从 `artifacts/<model>/model.onnx`（ONNX Runtime，轻量快速）加载，若无 ONNX 则回退 `artifacts/<model>/model.keras`（TensorFlow）。从源码克隆后，可下载 Release 的 `weights-v1.1.0.zip` 解压到仓库根目录，或按下一步自行训练。

### 3. 训练

```bash
# 训练单个模型（产物写入 artifacts/<model>/）
PYTHONPATH=src python -m digitrec.train --model cnn --epochs 15

# 训练全部五个模型
python scripts/train_all.py --epochs 15
```

`artifacts/<model>/` 会生成 `model.keras`、`history.json`、`metrics.json`、`train_log.txt`。权重不入 Git（见 `.gitignore`），指标与图表入库。

### 4. 评估与报告

```bash
PYTHONPATH=src python -m digitrec.evaluate --samples 10000
```

生成 `artifacts/stress_metrics.json` 与 `artifacts/reports/`：

- `comparison.md` / `comparison.json`：模型对比、TTA/集成摘要、压力测试矩阵
- `training_curves.png`、`accuracy_comparison.png`、`complexity_comparison.png`、`stress_accuracy.png`

### 5. 导出 ONNX 与打包 exe

```bash
python scripts/export_onnx.py                 # 导出五模型 model.onnx 并校验 1000 张
python scripts/build_exe.py                   # 打包 dist/DigitRecognition/DigitRecognition.exe + zip
```

打包细节、体积构成与排错见 [`packaging/README.md`](packaging/README.md)。

### 6. 测试

```bash
python -m pytest tests -q
```

## 项目结构

```text
digit-recognition/
├─ src/digitrec/
│  ├─ config.py / paths.py      全局常量、路径
│  ├─ data.py                   MNIST 缓存、分层划分、增强、tf.data
│  ├─ models/                   五模型工厂与 registry
│  ├─ preprocess.py             图像预处理 + 步骤快照 + TTA 视图
│  ├─ train.py                  配置化训练入口
│  ├─ complexity.py             参数量 / MACs / FLOPs / 推理计时
│  ├─ evaluate.py               压力测试 / TTA / 集成 / 报告生成
│  ├─ infer.py                  Predictor（single / tta / ensemble；ONNX 优先，Keras 回退）
│  ├─ onnx_export.py            Keras → ONNX 导出与数值校验
│  └─ gui/                      Tkinter 决定版 GUI
├─ scripts/                     prepare_data.py / train_all.py / run_gui.py / export_onnx.py / build_exe.py
├─ tests/                       pytest（数据、预处理、模型、复杂度、推理、评估、GUI）
├─ artifacts/                   metrics/history/报告图入库；权重不入库（Release 附件）
├─ docs/                        需求、架构、路线图、实验报告
├─ packaging/                   PyInstaller spec 与打包说明
├─ data/                        MNIST 本地缓存与 user_samples（不入库）
└─ legacy/                      旧版作业源码（仅本机对照，不入库）
```

## 文档

- [`docs/01-requirements.md`](docs/01-requirements.md)：课程原始要求（含截图转录）+ 功能/非功能需求
- [`docs/02-architecture.md`](docs/02-architecture.md)：模块划分、数据流、预处理规范、复杂度口径
- [`docs/03-roadmap.md`](docs/03-roadmap.md)：里程碑与验收
- [`docs/report/实验报告.md`](docs/report/实验报告.md)：按课程 5 节目录撰写的完整实验报告
- [`CHANGELOG.md`](CHANGELOG.md)：版本记录

## 已知限制

- 压力测试中极细笔画（3×3 腐蚀）与强高斯噪声下卷积模型准确率显著下降，实际使用应依赖 GUI 的预处理归一化
- 暂不支持多位数切分识别、批量文件夹识别与移动端部署（计划后续版本）
- exe 仅支持 Windows 10/11 x64；体积 126 MB（ONNX Runtime 已替代 TensorFlow，仍比纯原生程序大）
- 仅支持单个手写数字（0–9）识别

## 许可

MIT，见 [`LICENSE`](LICENSE)。
