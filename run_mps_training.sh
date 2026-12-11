#!/bin/zsh
set -euo pipefail

SCRIPT_DIR=${0:A:h}
YOLO_PYTHON=/opt/miniconda3/envs/yolo/bin/python
DATASET_DIR="$SCRIPT_DIR/output/drone_poisson_15000"
RUN_DIR="$SCRIPT_DIR/training_runs/yolov8n_drone_mps_15000"
PAPER_DIR="$SCRIPT_DIR/../paper_complex_background"

if [[ ! -f "$DATASET_DIR/data.yaml" ]]; then
  print -u2 "Dataset is currently unsplit. Create train/val and data.yaml before training."
  exit 1
fi

"$YOLO_PYTHON" "$SCRIPT_DIR/verify_dataset.py" --dataset "$DATASET_DIR"
"$YOLO_PYTHON" "$SCRIPT_DIR/train_yolov8n_mps.py"
"$YOLO_PYTHON" "$SCRIPT_DIR/evaluate_yolov8n.py"
"$YOLO_PYTHON" "$PAPER_DIR/evaluate_reviewed_video.py" \
  --weights "$RUN_DIR/weights/best.pt" \
  --name yolov8n_drone_mps_15000_best \
  --mode all
"$YOLO_PYTHON" "$PAPER_DIR/render_evaluated_model_videos.py" \
  --evaluation "$PAPER_DIR/output/final_results/metrics/reviewed_video_evaluation/yolov8n_drone_mps_15000_best" \
  --prefix 05_yolov8n_drone_mps_15000_best \
  --roi-prefix 06_yolov8n_drone_mps_15000_best \
  --title "YOLOv8n 15000 best"
