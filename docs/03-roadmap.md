# 03 · 路线图

状态：`[ ]` 未开始，`[x]` 已完成。每个里程碑独立可交付。

## M0 · 要求还原与仓库骨架（2026-12-27）

- [x] 转录课程平台原始要求（基本 + 进阶 + 报告目录）到 `docs/01-requirements.md`
- [x] 功能 / 非功能需求编号化，明确 99% 准确率为硬指标
- [x] 决定版（Ultimate）范围冻结：5 模型、99.5% 目标、压力测试、TTA/集成
- [x] 确定技术栈与模块边界（`docs/02-architecture.md`）
- [x] 本地仓库初始化、`README`、`LICENSE`、`.gitignore`、`requirements.txt`
- [x] GitHub 公开仓库 `YUXIANG-XIAO123/digit-recognition`
- **DoD**：文档齐全，需求来源可追溯；不写业务代码

## M1 · 数据与预处理 + 核心测试（2026-12-27 完成）

- [x] `config.py`、`paths.py`、`data.py`：MNIST 本地缓存、分层验证集（54000 / 6000 / 10000）、轻量增强（±2px、±10°）、tf.data 管道
- [x] `scripts/prepare_data.py`：离线缓存复制/校验与数据统计
- [x] `preprocess.py`：完整 MNIST 风格预处理（自动极性、Otsu 阈值、去孤立噪点、裁剪、20×20、28×28 质心居中、归一化）+ 步骤快照 + TTA 视图
- [x] `tests/test_data.py`、`tests/test_preprocess.py`、`tests/test_config_paths.py`：40 项测试全部通过（12.6 s）
- **DoD**：不联网可重复加载；预处理单测全绿；`python -m pytest tests -q` → 40 passed

## M2 · 五模型训练与评估（2026-12-27 完成）

- [x] `models/`：MLP / LeNet-5 / CNN / MiniVGG / MiniResNet 工厂 + registry，结构注释完整
- [x] `train.py`：固定种子、分层验证、轻量增强、早停与最优权重回滚、历史/日志/指标落盘
- [x] `complexity.py` + `evaluate.py`：测试准确率、参数量、FLOPs/MACs、模型体积、CPU 推理中位耗时；对比表（JSON/Markdown）+ 训练曲线与对比图
- [x] 实测（15 epochs、seed=42、增强、batch=128）：**cnn 99.64%**、minivgg 99.65%、miniresnet 99.53%、lenet5 99.04%、mlp 98.86%；写入 `artifacts/<model>/metrics.json`，**CNN 达到 ≥ 99.5% 目标（课程底线 99.0%）**
- **DoD**：一条命令产出全部报告数据与图；99.5% 目标有实测证据

## M3 · 压力测试、推理与 GUI 重做

- [x] 压力测试集（旋转 ±15°、平移 4px、缩放 0.8/1.2、笔画加粗/变细、高斯噪声）全量评估完成：旋转/平移/缩放多数仍 ≥ 98.8%，`thin` 退化到 42–48%，`noise(σ=0.2)` 退化到 10–13%（MLP 73.7%）
- [x] TTA 与集成增益实测：最佳单模型 minivgg 99.65% → TTA 99.66%（+0.01pp）；集成（minivgg+cnn+miniresnet）**99.68%**（+0.03pp）
- [x] `artifacts/reports/comparison.md`、`comparison.json`、`stress_metrics.json` 与 4 张图已生成并入库
- [x] `infer.py`：权重加载、single / tta / ensemble 三种模式、Top-1 / 置信度 / Top-3 / 耗时
- [x] `gui/`：Tkinter 画布（笔粗、撤销/重做、清空、不丢笔）、上传、自动识别、预处理步骤缩略图、Top-3 概率条、模型切换、模式切换、历史记录、手写样本保存入口、高 DPI、后台线程
- **DoD**：手绘 0–9 各若干次识别记录；上传白底/黑底图片均正常；离线 GUI 启动 ≤ 3 秒（待实机验收）

## M4 · 报告与发布

- [ ] 按课程 5 节目录成稿（引言 / CNN 模型 / 系统 / 实验结果 / 心得），新增进阶节“计算复杂度与压力测试”；核心代码带注释
- [ ] 1920×1080 以上截图与高清图表入报告
- [ ] 权重与报告随 GitHub Release v1.0.0 发布；README 补最终截图与复现步骤
- **DoD**：仓库公开可复现；Release 附件可离线运行 GUI；报告可提交/答辩

## v1.1 候选（不阻塞 v1.0.0）

- 多位数切分识别
- TFLite / ONNX 导出
- 基于 `data/user_samples/` 的在线微调面板
