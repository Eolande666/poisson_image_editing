#!/bin/zsh
set -euo pipefail

SCRIPT_DIR=${0:A:h}
YOLO_PYTHON=/opt/miniconda3/envs/yolo/bin/python

"${YOLO_PYTHON}" "${SCRIPT_DIR}/train_yolov8n_mps.py"
"${YOLO_PYTHON}" "${SCRIPT_DIR}/evaluate_yolov8n.py" \
  --split val \
  --imgsz 640 \
  --repeats 3
