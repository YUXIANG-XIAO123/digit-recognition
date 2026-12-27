# 03 · 路线图

状态：`[ ]` 未开始，`[x]` 已完成。每个里程碑独立可交付。

## M0 · 要求还原与仓库骨架（2026-12-27）

- [x] 转录课程平台原始要求（基本 + 进阶 + 报告目录）到 `docs/01-requirements.md`
- [x] 功能 / 非功能需求编号化，明确 99% 准确率为硬指标
- [x] 确定技术栈与模块边界（`docs/02-architecture.md`）
- [x] 本地仓库初始化、`README`、`LICENSE`、`.gitignore`、`requirements.txt`
- **DoD**：文档齐全，需求来源可追溯；不写业务代码

## M1 · 数据与预处理 + 核心测试

- [ ] `config.py`、`paths.py`、`data.py`：MNIST 本地缓存/加载、分层验证集、增强、tf.data 管道
- [ ] 下载/校验脚本 `scripts/prepare_data.py`（含离线缓存校验）
- [ ] `preprocess.py`：完整 MNIST 风格预处理 + 步骤可视化导出
- [ ] `tests/test_preprocess.py`：白底/黑底、偏移、小数字、空白图的合成用例
- **DoD**：不联网可重复加载；预处理单测覆盖 8+ 用例全绿

## M2 · 三模型训练与评估

- [ ] `models.py`：MLP / CNN / LeNet-5 工厂，结构注释完整
- [ ] `train.py`：固定种子、早停、最优权重、训练历史与日志落盘
- [ ] `complexity.py` + `evaluate.py`：准确率、参数量、FLOPs/MACs、推理时间，对比表（JSON/Markdown）+ 曲线/柱状图
- [ ] 实测：**CNN 测试准确率 ≥ 99.0%**，写入 `artifacts/metrics.json`
- **DoD**：`python -m digitrec.evaluate` 一条命令产出全部报告数据与图；99% 门槛有实测证据

## M3 · 推理与 GUI 重做

- [ ] `infer.py`：权重加载、Top-1 / 置信度 / Top-3 / 耗时
- [ ] `gui/`：Tkinter 画布（粗细、撤销、清空）、上传图片、自动识别、模型切换、结果面板
- [ ] 1080p 截图若干（手绘识别、上传识别、预处理步骤对比）
- **DoD**：手写 0–9 各识别稳定；上传白底/黑底图片都能识别；GUI 启动不加载 MNIST

## M4 · 报告与发布

- [ ] 按课程 5 节目录成稿（引言 / CNN 模型 / 系统 / 实验结果 / 心得），核心代码带注释
- [ ] 高分辨率图表与 GUI 截图入报告
- [ ] 打包 `artifacts/` 权重与历史，GitHub 仓库建仓 + Release v1.0.0
- **DoD**：仓库公开可复现，Release 附件可离线运行 GUI；报告可提交/答辩


---

## 附：决定版增补（2026-12-27 冻结）

- M2 模型矩阵改为 5 个（MLP / LeNet-5 / CNN / MiniVGG / MiniResNet），准确率目标 99.5%（底线 99.0%）。
- M3 增加压力测试集（旋转/平移/缩放/粗细/噪声）与 TTA/集成增益评估。
- M4 增加 GUI 手写样本采集入口（`data/user_samples/`）与 TTA/集成模式切换。
- M5 报告增加“计算复杂度与压力测试”章节；多位数识别、ONNX/TFLite 导出与在线微调面板放入 v1.1。
