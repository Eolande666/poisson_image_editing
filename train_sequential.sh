#!/bin/bash
# Sequential training chain: wait for the YOLO11n run to finish 100 epochs,
# then start the RT-DETR-L run (60 epochs). Keeps the machine awake throughout.
# Launch detached: nohup ./train_sequential.sh > training_runs/sequential_chain.log 2>&1 &

set -u
cd /Users/eolande/vscode_project/poisson_image_editing || exit 1

CHAIN_LOG="training_runs/sequential_chain.log"
YOLO_PATTERN="train_yolov8n_mps.py --model models/yolo11n.pt"
YOLO_RESULTS="training_runs/yolo11n_drone_mps_15000/results.csv"

log() { echo "$(date '+%F %T') $*" >> "$CHAIN_LOG"; }

log "chain started"

# 1) wait for the YOLO11n training process to exit
while true; do
    yolo_pid=$(pgrep -f "$YOLO_PATTERN" | head -1)
    [ -z "$yolo_pid" ] && break
    if ! kill -0 "$yolo_pid" 2>/dev/null; then
        break
    fi
    sleep 60
done
log "yolo11n process exited"

# 2) confirm it reached 100 epochs; otherwise do not start RT-DETR
epochs=$(tail -n +2 "$YOLO_RESULTS" 2>/dev/null | tail -1 | cut -d, -f1)
if [ -z "$epochs" ] || [ "$epochs" -lt 100 ]; then
    log "yolo11n stopped at epoch ${epochs:-0}/100 — NOT starting RT-DETR; check the training log"
    exit 1
fi
log "yolo11n finished 100 epochs"

# 3) start RT-DETR-L (60 epochs, batch 4, MPS-native sampling patch)
log "starting rtdetr-l training (60 epochs, batch 4, native)"
nohup caffeinate -i /opt/miniconda3/envs/yolo/bin/python train_rtdetr_mps.py \
    --epochs 60 --batch 4 --sampling native \
    > training_runs/rtdetr_l_drone_mps_15000.train.log 2>&1 &
rtdetr_pid=$!
log "rtdetr-l training started (pid $rtdetr_pid)"

# 4) wait for RT-DETR, then report its exit
wait "$rtdetr_pid"
rtdetr_code=$?
log "rtdetr-l training exited with code $rtdetr_code"

rt_epochs=$(tail -n +2 "training_runs/rtdetr_l_drone_mps_15000/results.csv" 2>/dev/null | tail -1 | cut -d, -f1)
if [ "$rtdetr_code" -eq 0 ] && [ -n "$rt_epochs" ] && [ "$rt_epochs" -ge 60 ]; then
    log "rtdetr-l finished 60 epochs — all training complete"
else
    log "rtdetr-l incomplete (epoch ${rt_epochs:-0}/60, exit $rtdetr_code) — rerun the same command to resume"
fi
