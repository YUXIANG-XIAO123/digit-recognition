# 打包 Windows 可执行程序（exe）

本项目提供 **ONNX Runtime 轻量版 exe**：训练仍在 TensorFlow/Keras 完成，打包前把 `.keras` 模型导出为 `.onnx`，GUI 运行时只需要 `tkinter + Pillow + NumPy + onnxruntime`，**不需要在 exe 中携带约 1.3 GB 的 TensorFlow**。

## 为什么之前直接 PyInstaller 打不出来 / 特别大

| 方案 | 问题 |
| --- | --- |
| 直接 `pyinstaller` 打包 TensorFlow 脚本 | TensorFlow 2.20 的 `tensorflow/python/_pywrap_tensorflow_common.dll` 单个文件就 **944 MB**，整个包 1.3 GB；PyInstaller 需要收集大量 hidden imports 与数据文件，容易缺 DLL/模块，启动慢、体积巨大，onefile 解压更慢 |
| 打包 Keras 3 模型加载 | Keras 3 依赖 `h5py / namex / optree / ml_dtypes` 等动态导入，静态分析易漏；且 `.keras` zip 格式在冻结环境里容易踩路径与导入坑 |
| 换 PyQt/Matplotlib 等 | 额外依赖增加打包体积与复杂度，与识别核心无关 |

**本仓库的做法**：把 5 个模型导出为 `.onnx`（每个 1–3 MB，数值与 Keras 一致，最大误差 < 1e-6），GUI 推理改为按“**model.onnx 优先、model.keras 回退**”加载，然后用 PyInstaller 只打包 onnxruntime 版 GUI，排除 tensorflow / keras / torch / matplotlib / pandas 等全部重依赖。

## 构建步骤

```bash
# 1) 准备环境（需要额外安装 onnxruntime / tf2onnx / onnx）
pip install -r requirements.txt

# 2) 确保已训练模型（artifacts/<model>/model.keras）
#    若使用 Release 的 weights-v1.0.0.zip，解压到仓库根目录即可

# 3) 一键构建（会自动导出 model.onnx、运行 PyInstaller、复制权重、打 zip）
python scripts/build_exe.py

# 可选参数
python scripts/build_exe.py --force-onnx   # 重新导出 ONNX
python scripts/build_exe.py --no-zip       # 只生成目录，不打 zip
```

产物：

```text
dist/DigitRecognition/
├─ DigitRecognition.exe        ← 双击运行（无黑色控制台窗口）
├─ _internal/                  ← Python 运行时、tkinter、Pillow、NumPy、onnxruntime 等
└─ artifacts/
   ├─ cnn/{model.onnx, metrics.json, onnx_meta.json}
   ├─ minivgg/...
   ├─ miniresnet/...
   ├─ lenet5/...
   └─ mlp/...
dist/DigitRecognition-v1.0.0-win64.zip
```

## 运行与迁移

- 整个 `DigitRecognition` 文件夹即绿色免安装版，可直接拷贝到其他 Windows 10/11 x64 机器（无需安装 Python 或 TensorFlow）
- `artifacts/` 必须与 exe 同级；`paths.py` 在 `sys.frozen` 时以 exe 所在目录为根
- 保存的手写样本写入 exe 同级的 `data/user_samples/<label>/`
- 若要替换模型，只需把新的 `model.onnx` 与 `metrics.json` 放入对应 `artifacts/<model>/`

## 验证记录（2026-12-27 实机）

- 五个模型 ONNX 导出校验（各 1000 张测试图）：ONNX 与 Keras 子集准确率完全一致，最大概率误差 4.2e-7 ~ 9.2e-7；ONNX 单张 CPU 推理 0.003–0.36 ms（远快于 TensorFlow 的 3–25 ms）
- 构建产物：`dist/DigitRecognition/DigitRecognition.exe`（5.51 MB），目录合计 **126 MB**，发布 zip **54 MB**（对比携带 TensorFlow 的 600 MB+ 方案）
- 启动验证：双击 `DigitRecognition.exe` 正常出现主窗口，模型下拉自动识别到 `cnn · 99.6%`（说明 exe 成功从同级 `artifacts/cnn/model.onnx` 加载权重）
- 识别验证：在 exe 窗口用鼠标手写数字 7，自动识别为 **7 / 置信度 99.99% / 耗时 134.6 ms**，Top-3、预处理步骤缩略图、历史记录全部正常（截图见 `docs/report/assets/gui_exe_recognition.png`）
- 体积主要来源：`_internal/onnxruntime`、NumPy OpenBLAS（约 20 MB）、Python 运行时与 Tcl/Tk、Pillow
