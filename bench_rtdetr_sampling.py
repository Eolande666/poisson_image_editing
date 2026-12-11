#!/usr/bin/env python3
"""Benchmark RT-DETR deformable-attention sampling on MPS.

Modes:
  fallback  -- original F.grid_sample path with PYTORCH_ENABLE_MPS_FALLBACK=1
  native    -- patched MPS-native bilinear sampling (no CPU fallback)

Also verifies the native implementation matches F.grid_sample numerically
(CPU reference, random tensors, both forward values and gradients).

Usage:
  PYTORCH_ENABLE_MPS_FALLBACK=1 python bench_rtdetr_sampling.py fallback
  python bench_rtdetr_sampling.py native
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from rtdetr_mps_sampling import apply_patch, bilinear_sample_mps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "drone_poisson_15000" / "data.yaml"
MODEL = ROOT / "models" / "rtdetr-l.pt"


def verify_numerics() -> None:
    """Compare native implementation against CPU F.grid_sample (values + grads)."""
    torch.manual_seed(0)
    value = torch.randn(2, 3, 17, 23, dtype=torch.float64, requires_grad=False)
    grid = (torch.rand(2, 5, 7, 2, dtype=torch.float64) - 0.5) * 2.6
    grid = grid.clone().requires_grad_(True)

    reference = F.grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    ours = bilinear_sample_mps(value, grid)

    value_err = (reference - ours).abs().max().item()
    print(f"forward max abs diff vs F.grid_sample: {value_err:.3e}")

    grid_grad = torch.randn_like(reference)
    reference.backward(grid_grad)
    ref_grad = grid.grad.clone()
    grid.grad.zero_()
    ours.backward(grid_grad)
    grad_err = (ref_grad - grid.grad).abs().max().item()
    print(f"grid grad max abs diff vs F.grid_sample: {grad_err:.3e}")
    if value_err > 1e-6 or grad_err > 1e-6:
        raise RuntimeError("native sampler does not match F.grid_sample")


def build_batch(batch_size: int):
    from ultralytics.models.rtdetr.train import RTDETRTrainer

    trainer = RTDETRTrainer(
        overrides=dict(
            model=str(MODEL),
            data=str(DATA),
            imgsz=640,
            batch=batch_size,
            device="mps",
            workers=0,
            deterministic=False,
            amp=False,
            fraction=1.0,
            save=False,
            plots=False,
        )
    )
    trainer._setup_train()
    batch = next(iter(trainer.train_loader))
    batch["img"] = batch["img"].to("mps").float() / 255.0
    for key in ("cls", "bboxes", "batch_idx"):
        batch[key] = batch[key].to("mps")
    return trainer.model, batch


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "native"
    batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    verify_numerics()

    if mode == "native":
        apply_patch()
        print("patched transformer.multi_scale_deformable_attn_pytorch -> MPS-native impl")
    else:
        assert torch.backends.mps.is_available()
        print("using original grid_sample path with PYTORCH_ENABLE_MPS_FALLBACK=1")

    model, batch = build_batch(batch_size)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)

    timings = []
    for iteration in range(12):
        optimizer.zero_grad()
        torch.mps.synchronize()
        started = time.perf_counter()
        loss, _ = model.loss(batch)
        loss.backward()
        torch.mps.synchronize()
        timings.append(time.perf_counter() - started)
        optimizer.step()
        if iteration == 0:
            print(f"first iteration loss: {float(loss):.4f}")
        elif iteration == 2:
            print(f"iteration {iteration} loss: {float(loss):.4f}")

    steady = timings[4:]
    median = statistics.median(steady)
    print(
        f"BENCH mode={mode} batch={batch_size} iterations={len(steady)} "
        f"median={median:.3f}s/iter mean={statistics.mean(steady):.3f}s/iter "
        f"best={min(steady):.3f}s/iter",
        flush=True,
    )


if __name__ == "__main__":
    main()
