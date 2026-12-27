# 02 · 架构设计

## 1. 技术选型

| 项 | 选择 | 理由 |
| --- | --- | --- |
| 语言 | Python 3.13 | 与原作业一致 |
| 深度学习 | TensorFlow 2.20 / Keras 3.11 | 原作业同栈；现有三个 `.keras` 权重可复用为基线 |
| GUI | 标准库 `tkinter` + Pillow | 原作业同栈；无需额外安装 GUI 库；本机已验证可用 |
| 图像处理 | Pillow + NumPy | 预处理链路的裁剪、缩放、居中都在 NumPy 上做，便于单测 |
| 图表 | Matplotlib + Seaborn | 与报告用图一致 |
| 测试 | pytest | 标准、轻量 |
| 权重与产物 | 不入 Git，随 GitHub Release 发布 | 仓库保持轻量 |

## 2. 目录与模块

```text
src/digitrec/
├─ __init__.py
├─ config.py        全局常量：路径、随机种子、类别数、输入尺寸、默认超参
├─ data.py          MNIST 加载 / 缓存 / 分层验证集划分 / 增强 / tf.data 管道
├─ models.py        模型工厂：mlp / cnn / lenet5；模型元信息（名称、说明）
├─ train.py         训练入口：固定种子、编译、回调、保存权重/历史/指标
├─ evaluate.py      评估入口：测试集准确率、参数量、FLOPs、推理耗时；对比表与图
├─ complexity.py    FLOPs/MACs 统计与推理计时（不依赖 TensorFlow 图外工具）
├─ preprocess.py    单图预处理（手绘/上传 → 28×28 模型输入），含步骤可视化
├─ infer.py         加载权重 + predict → Top-1/置信度/Top-3/耗时
├─ paths.py         产物/数据路径解析（基于项目根）
└─ gui/
   ├─ app.py        Tkinter 主窗口：画布、按钮、模型选择、结果面板
   ├─ canvas.py     手写画布组件（线条、粗细、撤销、清空、导出灰度图）
   └─ widgets.py    结果条、Top-3 概率条、预览缩放等通用控件
```

命令行入口（`python -m digitrec.xxx` 或 `scripts/` 薄封装）：

```text
python -m digitrec.train --model cnn
python -m digitrec.evaluate --models mlp,cnn,lenet5
python -m digitrec.gui
```

## 3. 数据流

```text
MNIST（data/ 本地缓存）
   │  load → float32 / 255
   ▼
训练集 ── 分层切 10% 验证集 ── 轻量增强 ── tf.data ──► train.py ──► artifacts/<model>/
测试集 ───────────────────────────────────────────────► evaluate.py ──► metrics.json + 图表

GUI
  用户绘制 / 上传图片
        ▼
  preprocess.py（灰度 → 自动反色 → 去噪 → 裁剪 → 20×20 → 28×28 居中 → 归一化）
        ▼
  infer.py（加载 artifacts/<model>/model.keras）→ Top-1 / 置信度 / Top-3 / 耗时
        ▼
  界面显示（数字、概率条、状态栏）
```

## 4. 预处理规范（关键）

MNIST 的约定：黑底白字，28×28，数字主体约 20×20 居中。

1. 转为灰度 `L`；
2. 自动判断前景：若边缘/背景偏暗、笔画偏亮，则反色，统一成“白底黑字”中间表示；
3. 阈值化求前景掩码（自适应阈值，最小面积过滤噪点）；
4. 取前景外接框，裁剪；
5. 等比缩放到最长边 20 像素（四周留 4 像素余量）；
6. 贴到 28×28 黑色画布，按前景质心对齐中心；
7. 归一化 `x / 255.0`，形状 `(1, 28, 28, 1)`。

所有步骤均为纯函数，便于对合成图像写单测。

## 5. 复杂度指标口径

| 指标 | 口径 |
| --- | --- |
| 参数量 | Keras `model.count_params()` |
| 计算量 | 每样本前向 MACs/FLOPs（1 MAC = 2 FLOPs），按卷积/全连接逐层解析公式计算，不依赖第三方库 |
| 推理时间 | 预热 10 次后，batch=1 单样本 CPU 取 100 次中位数（ms） |
| 测试准确率 | 10,000 张测试集一次性评估 |

## 6. 训练配置（默认）

| 项 | 默认值 |
| --- | --- |
| 优化器 | Adam，初始学习率 1e-3 |
| 损失 | sparse_categorical_crossentropy（标签不做 one-hot，减少内存） |
| Batch size | 128 |
| Epochs | 10（早停 patience=3，恢复最优权重） |
| 验证集 | 训练集分层 10%（每类 5400 / 600） |
| 种子 | 42（Python / NumPy / TensorFlow） |
| 增强 | 随机平移 ±2 像素、旋转 ±10°，仅在训练集 |

## 7. 错误处理与日志

- CLI 与 GUI 均不裸抛异常，统一捕获并给出中文提示；
- 训练日志同时写入 `artifacts/<model>/train_log.txt`；
- GUI 加载不到模型时给出明确提示与补救命令（`python -m digitrec.train`），不崩溃。


## 8. 决定版增补（v1.0 冻结）

- 模型矩阵（`models/registry.py`）：`mlp`、`lenet5`、`cnn`、`minivgg`、`miniresnet`，统一接口 `build_model(name) -> keras.Model`。
- 复杂度（`complexity.py`）：参数量、MACs/FLOPs（逐层解析卷积/全连接公式）、模型文件体积、CPU 推理耗时（batch=1，预热 10 次后取 100 次中位数）。
- 压力测试（`evaluate.py --stress`）：基于 MNIST 测试集生成旋转/平移/缩放/粗细/噪声五类变体，固定种子，产出 `artifacts/stress_metrics.json`。
- 推理模式（`infer.py`）：`single` / `tta`（±1px 平移与 ±8° 旋转平均）/ `ensemble`（Top-3 模型软投票）；GUI 可切换。
- GUI 采集：手写结果确认后可选“保存样本”，写入 `data/user_samples/<label>/<timestamp>.png`（不入库）。
- 产物布局：`artifacts/<model>/{model.keras,history.json,metrics.json,train_log.txt}`、`artifacts/reports/{comparison.md,comparison.json,*.png}`、`artifacts/stress_metrics.json`。
