#!/usr/bin/env python3
"""Probe RT-DETR-L training on MPS: forward/backward memory and throughput.

Runs one epoch on a 1% fraction of the training set (no validation) at a
requested batch size and reports peak MPS memory and iterations per second.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import torch
from ultralytics import RTDETR

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "drone_poisson_15000" / "data.yaml"
MODEL = ROOT / "models" / "rtdetr-l.pt"
PROJECT = ROOT / "training_runs"
NAME = "_rtdetr_probe"


def main() -> None:
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    run_dir = PROJECT / NAME
    if run_dir.exists():
        shutil.rmtree(run_dir)

    model = RTDETR(str(MODEL))
    started = time.perf_counter()
    model.train(
        data=str(DATA),
        epochs=1,
        imgsz=640,
        batch=batch,
        device="mps",
        workers=0,
        project=str(PROJECT),
        name=NAME,
        exist_ok=True,
        pretrained=True,
        fraction=0.01,
        val=False,
        save=False,
        plots=False,
        amp=False,
        deterministic=False,
        verbose=True,
    )
    elapsed = time.perf_counter() - started
    peak = torch.mps.current_allocated_memory() / 2**30
    peak_driver = torch.mps.driver_allocated_memory() / 2**30
    print(
        f"PROBE batch={batch} elapsed={elapsed:.1f}s "
        f"peak_allocated={peak:.2f}GiB peak_driver={peak_driver:.2f}GiB",
        flush=True,
    )
    shutil.rmtree(run_dir)


if __name__ == "__main__":
    main()
