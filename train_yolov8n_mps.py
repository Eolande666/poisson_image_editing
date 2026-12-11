#!/usr/bin/env python3
"""Train the one-class drone detector on Apple MPS with automatic checkpoint resume."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO, __version__ as ultralytics_version


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "output" / "drone_poisson_15000" / "data.yaml"
DEFAULT_MODEL = ROOT.parent / "yolo" / "ultralytics-8.4.7" / "yolov8n.pt"
DEFAULT_PROJECT = ROOT / "training_runs"
DEFAULT_NAME = "yolov8n_drone_mps_15000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from yolov8n.pt; fail if the named run already has a checkpoint.",
    )
    return parser.parse_args()


def require_mps() -> None:
    if not torch.backends.mps.is_built():
        raise RuntimeError("This PyTorch build has no MPS support.")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Run this script from the local macOS yolo environment.")
    probe = torch.ones(1, device="mps")
    if probe.device.type != "mps":
        raise RuntimeError("MPS probe tensor was not placed on the GPU.")


def completed_epochs(results_csv: Path) -> int:
    if not results_csv.is_file():
        return 0
    rows = [line for line in results_csv.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    return int(float(rows[-1].split(",", 1)[0])) if rows else 0


def interrupted(last_checkpoint: Path) -> None:
    print("\nTraining interrupted after the current completed epoch.")
    if last_checkpoint.is_file():
        print(f"Checkpoint kept at: {last_checkpoint}")
        print("Run the same command again to resume automatically.")
    raise SystemExit(130)


def main() -> None:
    args = parse_args()
    data = args.data.resolve()
    model_path = args.model.resolve()
    project = args.project.resolve()
    run_dir = project / args.name
    last_checkpoint = run_dir / "weights" / "last.pt"

    if not data.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLOv8n weights not found: {model_path}")
    require_mps()

    if args.fresh and last_checkpoint.exists():
        raise FileExistsError(
            f"A resumable checkpoint already exists: {last_checkpoint}. "
            "Use a different --name or omit --fresh to continue it."
        )

    epochs_done = completed_epochs(run_dir / "results.csv")
    if last_checkpoint.is_file() and epochs_done >= args.epochs and not args.fresh:
        print(f"Training already completed {epochs_done}/{args.epochs} epochs; nothing to resume.")
        return

    project.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    environment = {
        "started_at": datetime.now().astimezone().isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics_version,
        "device": "mps",
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "data": str(data),
        "initial_model": str(model_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "checkpoint_policy": "last.pt every epoch; epoch*.pt every save_period epochs",
    }
    (run_dir / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if last_checkpoint.is_file() and not args.fresh:
        print(f"Resuming from {last_checkpoint}")
        model = YOLO(str(last_checkpoint))
        try:
            model.train(resume=True, device="mps", workers=0)
        except KeyboardInterrupt:
            interrupted(last_checkpoint)
        return

    print(f"Starting a new MPS run from {model_path}")
    model = YOLO(str(model_path))
    try:
        model.train(
            data=str(data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device="mps",
            workers=0,
            project=str(project),
            name=args.name,
            exist_ok=True,
            pretrained=True,
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            cos_lr=True,
            patience=20,
            save=True,
            save_period=args.save_period,
            seed=20260817,
            deterministic=True,
            single_cls=False,
            cache=False,
            amp=False,
            plots=True,
            val=True,
            rect=False,
            multi_scale=0.0,
            close_mosaic=10,
            mosaic=0.1,
            mixup=0.0,
            degrees=2.0,
            translate=0.05,
            scale=0.15,
            hsv_h=0.01,
            hsv_s=0.25,
            hsv_v=0.18,
        )
    except KeyboardInterrupt:
        interrupted(last_checkpoint)


if __name__ == "__main__":
    main()
