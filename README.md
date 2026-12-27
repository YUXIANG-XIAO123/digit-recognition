# digit-recognition

基于卷积神经网络的手写数字识别系统（Python + TensorFlow/Keras + Tkinter），对 2025 年 Python 程序设计课程实验的工程化重做。

## 目标

- 满足课程原始要求：CNN 识别 MNIST，测试集准确率 ≥ 99%；GUI 支持手写绘制与上传图片并显示识别结果。
- 补齐当时未做扎实的部分：可复现训练、离线运行、规范预处理、完整测试、可打包发布的模型权重。
- 可选进阶：对比 MLP / CNN / LeNet-5 的准确率与计算复杂度（参数量、计算量、推理时间）。

## 环境

| 项 | 值 |
| --- | --- |
| Python | 3.13（建议 `D:\Scripts\python.exe`，已装 TensorFlow 2.20 / Keras 3.11） |
| 依赖 | 见 `requirements.txt` |
| GUI | 标准库 `tkinter`（无需额外安装） |

## 当前阶段

M0 规格与仓库骨架。代码与实验数据在后续里程碑补齐，详见 `docs/03-roadmap.md`。

## 目录

```text
digit-recognition/
├─ src/digitrec/     核心代码包（data / models / train / evaluate / preprocess / gui）
├─ tests/            单元测试（pytest）
├─ scripts/          独立脚本（下载数据、导出报告等）
├─ docs/             需求、架构、路线图
├─ artifacts/        训练产物与图表（模型权重不入库，发布时作为 Release 附件）
├─ data/             MNIST 数据集本地缓存（不入库）
└─ legacy/           旧版作业代码（仅本机对照，不入库）
```

## 文档

- `docs/01-requirements.md`：课程原始要求（截图转录）+ v1 功能与非功能需求
- `docs/02-architecture.md`：模块划分、数据流、预处理规范
- `docs/03-roadmap.md`：里程碑与验收口径

## 许可

MIT，见 `LICENSE`。

## 路线与计划（Ultimate 决定版）

- 课程硬要求：CNN + MNIST、准确率 ≥ 99%、GUI 支持手绘/上传识别。
- 决定版目标：CNN 99.5%、5 模型对比（准确率/参数量/FLOPs/推理耗时）、压力测试、TTA/集成、重做的 Tkinter GUI、报告与 Release。
- 详见 `docs/01-requirements.md`、`docs/02-architecture.md`、`docs/03-roadmap.md`。
