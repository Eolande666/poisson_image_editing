#!/usr/bin/env python3
"""Validate a generated single-class YOLO dataset and create a visual sample sheet."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def source_background_group(background: str) -> str:
    match = re.search(r"(?:^|_)s(\d+)(?:_|$)", Path(background).stem)
    return f"source_{match.group(1)}" if match else Path(background).stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--preview-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260817)
    return parser.parse_args()


def image_files(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 fields")
        class_id = int(parts[0])
        values = tuple(float(value) for value in parts[1:])
        if class_id != 0:
            raise ValueError(f"{path}:{line_number}: only class 0 (drone) is allowed")
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"{path}:{line_number}: normalized values must be in [0, 1]")
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError(f"{path}:{line_number}: box width/height must be positive")
        boxes.append((class_id, *values))
    return boxes


def draw_preview(
    samples: list[tuple[str, Path, list[tuple[int, float, float, float, float]]]],
    output: Path,
) -> None:
    tile_width, tile_height = 480, 320
    columns = 3
    rows = (len(samples) + columns - 1) // columns
    canvas = np.full((rows * tile_height, columns * tile_width, 3), 255, dtype=np.uint8)

    for index, (split, image_path, boxes) in enumerate(samples):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unable to read {image_path}")
        height, width = image.shape[:2]
        scale = min(tile_width / width, (tile_height - 28) / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        x_offset = (tile_width - resized_width) // 2
        y_offset = 28 + (tile_height - 28 - resized_height) // 2

        row, column = divmod(index, columns)
        tile_x, tile_y = column * tile_width, row * tile_height
        canvas[
            tile_y + y_offset : tile_y + y_offset + resized_height,
            tile_x + x_offset : tile_x + x_offset + resized_width,
        ] = resized
        cv2.putText(
            canvas,
            f"{split}: {image_path.name}",
            (tile_x + 8, tile_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        for _class_id, center_x, center_y, box_width, box_height in boxes:
            x1 = tile_x + x_offset + round((center_x - box_width / 2) * resized_width)
            y1 = tile_y + y_offset + round((center_y - box_height / 2) * resized_height)
            x2 = tile_x + x_offset + round((center_x + box_width / 2) * resized_width)
            y2 = tile_y + y_offset + round((center_y + box_height / 2) * resized_height)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)

    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Unable to write preview: {output}")


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    manifest_path = dataset / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (dataset / "images" / "train").is_dir():
        splits = tuple(
            split
            for split in ("train", "val", "test")
            if (dataset / "images" / split).is_dir()
        )
    else:
        splits = ("all",)

    report: dict[str, object] = {
        "dataset": str(dataset),
        "class_names": {"0": "drone"},
        "splits": {},
        "total_images": 0,
        "total_objects": 0,
        "total_empty_images": 0,
        "small_objects_at_640": 0,
        "small_object_ratio_at_640": 0.0,
        "image_sizes": {},
        "invalid_items": [],
    }
    preview_candidates: dict[str, list[tuple[str, Path, list[tuple[int, float, float, float, float]]]]] = defaultdict(list)

    for split in splits:
        image_dir = dataset / "images" if split == "all" else dataset / "images" / split
        label_dir = dataset / "labels" if split == "all" else dataset / "labels" / split
        images = image_files(image_dir)
        labels_by_stem = {
            path.stem: path for path in label_dir.glob("*.txt") if path.is_file()
        }
        split_objects = 0
        split_empty = 0
        for image_path in images:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                report["invalid_items"].append(f"unreadable image: {image_path}")
                continue
            height, width = image.shape[:2]
            size_key = f"{width}x{height}"
            report["image_sizes"][size_key] = report["image_sizes"].get(size_key, 0) + 1
            if (width, height) != (640, 640):
                report["invalid_items"].append(
                    f"unexpected image size {width}x{height}: {image_path}"
                )
            label_path = labels_by_stem.pop(image_path.stem, None)
            if label_path is None:
                report["invalid_items"].append(f"missing label: {image_path}")
                continue
            try:
                boxes = parse_label(label_path)
            except ValueError as error:
                report["invalid_items"].append(str(error))
                continue
            split_objects += len(boxes)
            split_empty += int(not boxes)
            for _class_id, _x, _y, width, height in boxes:
                if (width * 640.0) * (height * 640.0) < 32.0**2:
                    report["small_objects_at_640"] += 1
            if boxes:
                preview_candidates[split].append((split, image_path, boxes))

        for orphan in labels_by_stem.values():
            report["invalid_items"].append(f"label without image: {orphan}")

        report["splits"][split] = {
            "images": len(images),
            "objects": split_objects,
            "empty_images": split_empty,
        }
        report["total_images"] += len(images)
        report["total_objects"] += split_objects
        report["total_empty_images"] += split_empty

    backgrounds_by_split: dict[str, set[str]] = defaultdict(set)
    source_groups_by_split: dict[str, set[str]] = defaultdict(set)
    actual_split_by_name: dict[str, str] = {}
    for split in splits:
        image_dir = dataset / "images" if split == "all" else dataset / "images" / split
        actual_split_by_name.update({path.stem: split for path in image_files(image_dir)})

    manifest_names: set[str] = set()
    for item in manifest.get("items", []):
        name = str(item["name"])
        manifest_names.add(name)
        manifest_split = str(item["split"])
        if actual_split_by_name.get(name) != manifest_split:
            report["invalid_items"].append(
                f"manifest split mismatch for {name}: "
                f"manifest={manifest_split}, actual={actual_split_by_name.get(name)}"
            )
        background = str(item["background"])
        backgrounds_by_split[manifest_split].add(background)
        source_groups_by_split[manifest_split].add(source_background_group(background))
    missing_manifest_items = sorted(set(actual_split_by_name) - manifest_names)
    if missing_manifest_items:
        report["invalid_items"].append(
            f"images missing from manifest: {len(missing_manifest_items)}"
        )
    overlaps = {}
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            shared = sorted(backgrounds_by_split[left] & backgrounds_by_split[right])
            overlaps[f"{left}-{right}"] = shared
            if shared:
                report["invalid_items"].append(
                    f"background leakage between {left} and {right}: {len(shared)} files"
                )
    report["background_overlap"] = overlaps

    source_overlaps = {}
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            shared = sorted(source_groups_by_split[left] & source_groups_by_split[right])
            source_overlaps[f"{left}-{right}"] = shared
            if shared:
                report["invalid_items"].append(
                    f"source background leakage between {left} and {right}: "
                    f"{len(shared)} original frames"
                )
    report["source_background_overlap"] = source_overlaps

    if report["total_objects"]:
        report["small_object_ratio_at_640"] = round(
            report["small_objects_at_640"] / report["total_objects"], 6
        )

    rng = random.Random(args.seed)
    selected = []
    per_split = max(1, args.preview_count // len(splits))
    for split in splits:
        candidates = preview_candidates[split]
        rng.shuffle(candidates)
        selected.extend(candidates[:per_split])
    selected = selected[: args.preview_count]
    if selected:
        draw_preview(selected, dataset / "dataset_preview.jpg")

    report_path = dataset / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["invalid_items"]:
        raise SystemExit(f"Dataset validation failed; see {report_path}")


if __name__ == "__main__":
    main()
