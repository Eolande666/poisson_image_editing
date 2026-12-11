#!/usr/bin/env python3
"""Atomically set the single detector class name to 'drone' in YOLO checkpoints."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path, nargs="+")
    return parser.parse_args()


def normalize(path: Path) -> None:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    backup = path.with_name(f"{path.stem}.pre_drone_name.pt")
    if not backup.exists():
        shutil.copy2(path, backup)

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        module = checkpoint.get(key)
        if module is not None:
            module.names = {0: "drone"}
    train_args = checkpoint.get("train_args")
    if isinstance(train_args, dict):
        train_args["single_cls"] = False

    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(checkpoint, temporary)
    reloaded = torch.load(temporary, map_location="cpu", weights_only=False)
    for key in ("model", "ema"):
        module = reloaded.get(key)
        if module is not None and module.names != {0: "drone"}:
            raise RuntimeError(f"Failed to update {key}.names in {path}")
    temporary.replace(path)
    print(f"Updated {path}; backup: {backup}")


def main() -> None:
    args = parse_args()
    for checkpoint in args.checkpoints:
        normalize(checkpoint)


if __name__ == "__main__":
    main()
