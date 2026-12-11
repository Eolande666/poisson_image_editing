#!/bin/zsh
set -euo pipefail

SCRIPT_DIR=${0:A:h}
YOLO_PYTHON=/opt/miniconda3/envs/yolo/bin/python
DATASET_DIR="$SCRIPT_DIR/output/drone_poisson_15000"

"$YOLO_PYTHON" "$SCRIPT_DIR/poisson_blend.py" \
  --backgrounds "$SCRIPT_DIR/backgrounds/m0_res0_static_yolo_640" \
  --output "$DATASET_DIR" \
  --total 15000 \
  --split \
  --val-ratio 0.20 \
  --test-ratio 0.0

"$YOLO_PYTHON" "$SCRIPT_DIR/verify_dataset.py" --dataset "$DATASET_DIR"
