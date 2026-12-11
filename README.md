# 无人机泊松融合数据集生成器

这个项目使用前景图及其二值掩码，把无人机随机缩放、旋转后融合到天空背景中，并同步生成可直接用于 Ultralytics YOLO 的检测标签。


## 项目概览

- **用途**：为无人机检测合成带标注的训练图片，减少逐张标注工作。
- **输入**：背景图片、无人机前景图片及同名二值掩码。
- **输出**：融合图片、YOLO 标签，以及数据集清单和统计信息。
- **主要入口**：`poisson_blend.py`；质量复核使用 `review_dataset.py`。

推荐流程：准备素材 → 小批量生成并检查 → 批量生成 → 人工复核 → 划分数据集 → 训练检测模型。仓库不包含示例中提到的数据与权重，需自行准备。

关联项目：[SAM 前景分割](https://github.com/Eolande666/sam) · [YOLO 检测](https://github.com/Eolande666/yolo)

当前素材：

- 356 张固定机位视频源背景，完整覆盖裁剪为 1049 张 `640×640` 训练背景；
- 1903 张精选无人机前景图；
- 1903 张与前景同名的 SAM 掩码。

## 融合方法

生成器依次执行：

1. 根据掩码裁出无人机，做随机旋转和缩放；
2. 在 LAB 色彩空间内匹配前景与目标背景区域；
3. 使用 OpenCV `seamlessClone` 做泊松融合，默认采用 `MIXED_CLONE`；
4. 用柔化后的目标掩码限制泊松求解区域，避免平坦天空中出现矩形色块；
5. 恢复部分高置信度前景核心，防止小目标被泊松融合完全淡化；
6. 根据最终掩码写出 YOLO 归一化边界框。

## 环境安装

建议使用 Python 3.9 或更高版本：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 快速开始

现有 `backgrounds/m0_res0_static_yolo_640/` 中的 1049 张背景已经全部是严格的 `640×640`，本轮实验直接复用，不再重新裁剪。生成15,000张并按源背景组划分train/val：

```bash
./generate_15000_dataset.sh
```

脚本使用80%/20%的train/val比例，不创建test集；同一原始视频背景产生的重叠640裁剪块不会跨集合。结果写入 `output/drone_poisson_15000/`，已有目录不会被自动覆盖。

直接运行生成器时，默认生成15,000张未划分数据：

```bash
python3 poisson_blend.py
```

先生成少量图片检查效果：

```bash
python3 poisson_blend.py --total 20 --output output_preview --clean
```

常用参数：

```text
--total N                 生成数量；0 表示与背景数量相同
--no-split                默认模式：生成未划分数据池
--split                   可选：按源背景分组创建train/val
--val-ratio 0.10          使用--split时的验证集背景组占比
--test-ratio 0.0          使用--split时的测试集比例；默认不创建test
--empty-ratio 0.15        无目标负样本占比
--min-objects 1           单图最少目标数
--max-objects 3           单图最多目标数
--min-width-ratio 0.035   目标宽度相对背景短边的最小比例
--max-width-ratio 0.20    目标宽度相对背景短边的最大比例
--clone-mode mixed        泊松模式：mixed 或 normal
--seed 20260817           随机种子，保证结果可复现
--resume                  跳过已完成的图像/标签对，继续中断的生成任务
```

正式15,000张数据使用 `--split --val-ratio 0.20 --test-ratio 0.0`，并按**原始源背景分组**避免固定场景信息泄漏。

查看所有参数：

```bash
python3 poisson_blend.py --help
```

## 目录结构

```text
poisson_image_editing/
├── backgrounds/
│   ├── m0_res0_static_11000_segments/  # 视频提取的原始静态背景
│   └── m0_res0_static_yolo_640/        # 供YOLO数据生成使用的640×640背景
├── foreground/
│   ├── images/                         # 无人机前景
│   └── masks_sam_prompted/             # 同名前景掩码
├── output/
│   └── drone_poisson_15000/             # 唯一保留的正式YOLO数据集
├── poisson_blend.py                     # 唯一运行入口
├── split_reviewed_dataset.py            # 人工复核后按源背景分组划分train/val
├── crop_backgrounds_for_yolo.py         # 背景无拉伸完整覆盖裁剪脚本
├── requirements.txt
└── README.md
```

## 输出格式

```text
output/drone_poisson_15000/
├── images/
│   ├── train/              # 11,908张训练图片
│   └── val/                # 3,092张验证图片
├── labels/
│   ├── train/
│   └── val/
├── data.yaml               # YOLO训练配置（仅train/val）
├── dataset_preview.jpg
├── dataset_report.json
└── manifest.json
```

- `images/`：泊松融合 JPG 图像，全部为640×640；
- `labels/`：与图像同名的 YOLO 标签，负样本对应空文本文件；
- 数据共15,000张，其中train 11,908张、val 3,092张，不创建test；共有25,581个无人机实例和2,179张负样本；
- 同一原始静态背景产生的所有重叠640裁剪块不会跨集合；
- `manifest.json`：随机种子、素材数量、数据集统计及每张图使用的背景/前景来源。

## 手动筛选融合质量

启动触控板友好的本地网页筛选器：

```bash
/opt/miniconda3/envs/yolo/bin/python review_dataset.py
```

浏览器会打开 `http://127.0.0.1:8765`。可以点击“保留”或“剔除”，也可以使用 `K`、`X`、方向键和撤销快捷键；每次决定都会自动写入 `review/review_state.json`，关闭后可以继续。若一张图只有部分融合目标效果不好，可以点击黄色YOLO框选中该目标，再点击“删除选中目标”：程序会使用该样本对应的原始640背景柔化恢复目标区域，并同步移除这一条YOLO标签；原图和原标签备份在 `review/original_images/`、`review/original_labels/`，可点击红色虚线框恢复。点击“应用筛选”后，整张剔除项会从有效的 `images/`、`labels/` 移到可恢复的 `rejected/`，同时更新清单和质检报告，不会立即永久删除。

## 15,000 张数据 + YOLOv8n MPS 训练

数据生成和质检完成后，`run_mps_training.sh` 会使用15,000张数据启动MPS训练及验证集指标/FPS记录：

```bash
./run_mps_training.sh
```

训练配置为唯一类别 `drone`、640 输入、batch 16、100 epochs、AdamW，并强制 `device=mps`。数据集本身只有类别 0，因此保持 `single_cls=False`，避免 Ultralytics 把显示名称改写成通用的 `item`。每轮都会更新：

```text
training_runs/yolov8n_drone_mps_15000/weights/last.pt
```

每 5 轮还会保留一个周期 checkpoint。训练中断后再次执行同一命令，会自动从 `last.pt` 接着训练；不会从头开始。

训练完成后的最终记录位于：

```text
training_runs/yolov8n_drone_mps_15000/evaluation/metrics.json
training_runs/yolov8n_drone_mps_15000/evaluation/metrics.csv
```

其中包括 Precision、Recall、mAP50、mAP50-95、三次 MPS 测速的 FPS 均值与标准差。YOLO 每轮的完整损失和验证指标保存在同一训练目录的 `results.csv`。

也可以只执行训练：

```bash
/opt/miniconda3/envs/yolo/bin/python train_yolov8n_mps.py
```

## 自定义素材

前景图和掩码必须使用相同的文件主名，例如：

```text
foreground/images/00001.jpg
foreground/masks_sam_prompted/00001.png
```

也可以通过参数使用其他目录：

```bash
python3 poisson_blend.py \
  --backgrounds path/to/backgrounds \
  --foregrounds path/to/images \
  --masks path/to/masks \
  --output path/to/output \
  --clean
```

掩码中像素值大于 127 的区域被视为无人机。程序会自动处理前景图与掩码尺寸不一致的情况。

## GitHub 整理版

本仓库仅包含源码、脚本和实验说明。上文素材数量及指标记录的是原本地实验，背景、前景、掩码、数据集、训练权重和输出文件需自行准备。`requirements.txt` 是融合流程的依赖；YOLO/RT-DETR 训练还需 torch、torchvision、Ultralytics 和对应外部模型源码。部分训练脚本保留本机路径和 MPS 设备设置，使用前请调整。
