#!/usr/bin/env python3
"""Crop static video backgrounds into native-size YOLO tiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
from tqdm import tqdm

from poisson_blend import image_files


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "backgrounds" / "m0_res0_static_11000_segments"
DEFAULT_OUTPUT = ROOT / "backgrounds" / "m0_res0_static_yolo_640"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create undistorted square tiles from static backgrounds. "
            "Images already at the target size are copied without re-encoding."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument(
        "--mode",
        choices=("cover", "center"),
        default="cover",
        help=(
            "cover: tile the full source and overlap only at right/bottom edges; "
            "center: emit one centered crop per source"
        ),
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete an existing output directory before generating crops.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cover_origins(length: int, size: int) -> list[int]:
    """Return size-aligned windows plus an edge-aligned final window."""
    if length < size:
        raise ValueError(f"source axis {length} is smaller than crop size {size}")
    origins = list(range(0, length - size + 1, size))
    edge = length - size
    if origins[-1] != edge:
        origins.append(edge)
    return origins


def main() -> None:
    args = parse_args()
    if args.size <= 0:
        raise ValueError("--size must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")

    sources = image_files(args.input)
    if not sources:
        raise RuntimeError(f"no background images found in {args.input}")
    input_root = args.input.resolve()
    output_root = args.output.resolve()
    if input_root == output_root:
        raise ValueError("input and output directories must be different")

    if output_root.exists():
        if not args.clean:
            raise FileExistsError(
                f"output exists: {output_root}; pass --clean to replace it"
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    rows: list[dict] = []
    source_sizes: Counter[str] = Counter()
    copied_without_reencoding = 0
    for index, source in enumerate(tqdm(sources, desc="Cropping backgrounds")):
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"unable to read {source}")
        height, width = image.shape[:2]
        source_sizes[f"{width}x{height}"] += 1
        if width < args.size or height < args.size:
            raise ValueError(
                f"{source.name} is {width}x{height}, smaller than {args.size}x{args.size}; "
                "upscaling is intentionally disabled"
            )

        if args.mode == "cover":
            x_origins = cover_origins(width, args.size)
            y_origins = cover_origins(height, args.size)
        else:
            x_origins = [(width - args.size) // 2]
            y_origins = [(height - args.size) // 2]

        suffix = source.suffix.lower()
        for tile_index, (y1, x1) in enumerate(
            (y, x) for y in y_origins for x in x_origins
        ):
            x2 = x1 + args.size
            y2 = y1 + args.size
            output_name = (
                f"static_yolo{args.size}_s{index:04d}_t{tile_index:02d}_"
                f"x{x1:04d}_y{y1:04d}{suffix}"
            )
            destination = output_root / output_name

            if width == args.size and height == args.size:
                shutil.copy2(source, destination)
                copied_without_reencoding += 1
            else:
                crop = image[y1:y2, x1:x2]
                if crop.shape[:2] != (args.size, args.size):
                    raise RuntimeError(f"invalid crop produced for {source}")
                parameters = (
                    [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
                    if suffix in {".jpg", ".jpeg"}
                    else []
                )
                if not cv2.imwrite(str(destination), crop, parameters):
                    raise RuntimeError(f"unable to write {destination}")

            rows.append(
                {
                    "output": destination.name,
                    "source": str(source.resolve()),
                    "source_index": index,
                    "tile_index": tile_index,
                    "source_width": width,
                    "source_height": height,
                    "crop_x1": x1,
                    "crop_y1": y1,
                    "crop_x2": x2,
                    "crop_y2": y2,
                    "sha256": sha256(destination),
                }
            )

    outputs = image_files(output_root)
    if len(outputs) != len(rows):
        raise RuntimeError(f"expected {len(rows)} outputs, found {len(outputs)}")
    for output in tqdm(outputs, desc="Verifying crops"):
        image = cv2.imread(str(output), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (args.size, args.size):
            raise RuntimeError(f"verification failed for {output}")

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": (
            "full-coverage square tiling with edge-aligned overlap; no resize, padding, or distortion"
            if args.mode == "cover"
            else "one centered square crop per source; no resize, padding, or distortion"
        ),
        "mode": args.mode,
        "input_directory": str(input_root),
        "output_directory": str(output_root),
        "target_size": [args.size, args.size],
        "source_count": len(sources),
        "output_count": len(outputs),
        "copied_without_reencoding": copied_without_reencoding,
        "cropped_and_encoded": len(outputs) - copied_without_reencoding,
        "source_size_distribution": dict(sorted(source_sizes.items())),
        "images": rows,
    }
    (output_root / "crop_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "images"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
