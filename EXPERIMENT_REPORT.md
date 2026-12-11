# YOLOv8n 无人机检测实验记录

记录时间：2026-08-17（Asia/Shanghai）

## 1. 数据集

数据集目录：`output/drone_poisson_8800`

生成方法遵循论文的设备级数据构建流程：固定输电场景背景、无人机前景与掩膜同步做尺度/旋转/姿态/位置/亮度扰动、OpenCV 泊松融合，并从最终掩膜自动生成 YOLO 单类别边界框。

| 子集 | 图像 | 无人机框 | 纯背景负样本 |
|---|---:|---:|---:|
| train | 7,027 | 12,032 | 1,040 |
| val | 887 | 1,527 | 123 |
| test | 886 | 1,521 | 126 |
| 合计 | 8,800 | 15,080 | 1,289 |

- 类别：仅 `0: drone`
- 背景素材：356 张
- 无人机前景/掩膜配对：1,903 对
- 640 输入下小目标比例（COCO 面积小于 32×32）：25.0531%
- 切分：约 80% / 10% / 10%，按背景图分组
- 背景泄漏检查：train-val、train-test、val-test 均为 0
- 完整性检查：8,800 张图像和 8,800 个标签文件，0 个非法或越界标注

详细机器可读记录：`output/drone_poisson_8800/dataset_report.json` 和 `manifest.json`。

## 2. 训练配置

| 配置 | 值 |
|---|---|
| 环境 | `/opt/miniconda3/envs/yolo` |
| Python | 3.12.7 |
| PyTorch | 2.9.1 |
| Ultralytics | 8.4.50 |
| 设备 | Apple MPS（日志识别为 Apple M5） |
| 初始权重 | `yolo/ultralytics-8.4.7/yolov8n.pt` |
| 类别数 | 1（drone） |
| 输入尺寸 | 640 |
| batch | 16 |
| 优化器 | AdamW |
| 初始学习率 | 0.001 |
| 随机种子 | 20260817 |
| AMP | 关闭（MPS 稳定性） |
| 目标轮数 | 100 |
| 当前已完成 | 5 |

每个完整 epoch 都更新 `weights/last.pt`，验证综合性能最好的权重保存为 `weights/best.pt`。训练中断后，训练脚本会自动检测并恢复 `last.pt` 的模型、优化器、学习率调度器和 epoch。

## 3. 当前训练进度

| Epoch | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 1 | 0.9460 | 0.8949 | 0.9411 | 0.5931 |
| 2 | 0.9515 | 0.9044 | 0.9519 | 0.6299 |
| 3 | 0.9319 | 0.9046 | 0.9527 | 0.6061 |
| 4 | 0.9336 | 0.9136 | 0.9590 | 0.6254 |
| 5 | 0.9561 | 0.8838 | 0.9497 | 0.6154 |

当前 `best.pt` 来自 epoch 2，`last.pt` 来自 epoch 5。完整逐轮损失和指标见 `training_runs/yolov8n_drone_mps_8800/results.csv`。

## 4. 独立 test 集阶段评测

使用当前 `best.pt`，在 886 张背景互斥的 test 图像上、batch 1、640 输入、MPS 设备评测：

| Precision | Recall | mAP50 | mAP50-95 | FPS（均值±标准差） |
|---:|---:|---:|---:|---:|
| 0.9441 | 0.8994 | 0.9479 | 0.6161 | 106.83 ± 8.74 |

三次 FPS：96.75、112.36、111.39。FPS 定义为 `1000 / (预处理 + 推理 + 后处理 ms/image)`，不含磁盘读取；三次均在同一 Apple MPS、batch 1、640 输入条件下完成。

机器可读结果：

- `training_runs/yolov8n_drone_mps_8800/evaluation/metrics.json`
- `training_runs/yolov8n_drone_mps_8800/evaluation/metrics.csv`

## 5. 断点续训

只继续训练：

```bash
/opt/miniconda3/envs/yolo/bin/python train_yolov8n_mps.py
```

重新执行完整流水线（已存在的 8,800 张数据会跳过，训练从 `last.pt` 恢复，训练结束后自动重新评测）：

```bash
./run_mps_training.sh
```

## 6. 结果边界

论文实验设计要求最终测试集由真实场景图像构成。本次工作区没有提供带无人机真值框的真实独立测试集，因此这里报告的是“背景互斥的合成 test 集”结果，可用于检查训练和数据流水线，但不能替代论文中的真实场景泛化结果。补充真实标注测试集后，可直接复用 `evaluate_yolov8n.py` 生成同口径指标。
