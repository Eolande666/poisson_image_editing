#!/usr/bin/env python3
"""Record P, R, mAP and repeatable end-to-end FPS for the trained detector."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "output" / "drone_poisson_15000" / "data.yaml"
DEFAULT_RUN = ROOT / "training_runs" / "yolov8n_drone_mps_15000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_RUN / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN / "evaluation")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; evaluation must use the same Apple GPU device.")
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    data = args.data.resolve()
    weights = args.weights.resolve()
    output = args.output.resolve()
    if not data.is_file():
        raise FileNotFoundError(data)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    if model.names != {0: "drone"}:
        raise RuntimeError(f"Checkpoint class names must be {{0: 'drone'}}, got {model.names}")
    runs = []
    first_metrics = None
    for repeat in range(args.repeats):
        metrics = model.val(
            data=str(data),
            split=args.split,
            imgsz=args.imgsz,
            batch=1,
            device="mps",
            workers=0,
            plots=repeat == 0,
            project=str(output),
            name=f"{args.split}_repeat_{repeat + 1}",
            exist_ok=True,
            verbose=True,
        )
        if first_metrics is None:
            first_metrics = metrics
        speed = {key: float(value) for key, value in metrics.speed.items()}
        timed_ms = sum(speed.get(key, 0.0) for key in ("preprocess", "inference", "postprocess"))
        fps = 1000.0 / timed_ms if timed_ms > 0 else 0.0
        runs.append({"repeat": repeat + 1, "speed_ms_per_image": speed, "fps": fps})

    assert first_metrics is not None
    fps_values = [run["fps"] for run in runs]
    report = {
        "evaluated_at": datetime.now().astimezone().isoformat(),
        "weights": str(weights),
        "data": str(data),
        "split": args.split,
        "device": "mps",
        "imgsz": args.imgsz,
        "batch": 1,
        "precision": float(first_metrics.box.mp),
        "recall": float(first_metrics.box.mr),
        "mAP50": float(first_metrics.box.map50),
        "mAP50-95": float(first_metrics.box.map),
        "fps_mean": statistics.mean(fps_values),
        "fps_std": statistics.stdev(fps_values) if len(fps_values) > 1 else 0.0,
        "fps_definition": "1000 / (preprocess + inference + postprocess ms/image), disk I/O excluded",
        "repeats": runs,
    }
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "split",
                "device",
                "imgsz",
                "precision",
                "recall",
                "mAP50",
                "mAP50-95",
                "fps_mean",
                "fps_std",
            ),
        )
        writer.writeheader()
        writer.writerow({key: report[key] for key in writer.fieldnames})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
