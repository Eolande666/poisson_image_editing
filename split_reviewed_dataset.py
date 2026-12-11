#!/usr/bin/env python3
"""Split a reviewed flat YOLO dataset into leakage-safe train/val sets."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--search-trials", type=int, default=50_000)
    return parser.parse_args()


def source_background_group(background: str) -> str:
    """Map overlapping 640 crops back to their original static frame."""
    match = re.search(r"(?:^|_)s(\d+)(?:_|$)", Path(background).stem)
    return f"source_{match.group(1)}" if match else Path(background).stem


def label_object_count(path: Path) -> int:
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def choose_validation_groups(
    groups: dict[str, list[dict[str, object]]],
    targets: tuple[int, int, int],
    seed: int,
    trials: int,
) -> set[str]:
    """Search deterministic shuffled prefixes for a count-balanced group split."""
    stats = {
        group: (
            len(items),
            sum(int(item["objects"]) for item in items),
            sum(int(item["objects"]) == 0 for item in items),
        )
        for group, items in groups.items()
    }
    keys = sorted(groups)
    rng = random.Random(seed)
    best_score: tuple[int, int, int, int] | None = None
    best_groups: set[str] | None = None

    for _ in range(max(1, trials)):
        rng.shuffle(keys)
        selected: list[str] = []
        current = [0, 0, 0]
        for group in keys:
            candidate = [current[index] + stats[group][index] for index in range(3)]
            if abs(candidate[0] - targets[0]) <= abs(current[0] - targets[0]):
                selected.append(group)
                current = candidate
            elif current[0] >= targets[0]:
                break

        score = (
            abs(current[0] - targets[0]),
            abs(current[1] - targets[1]),
            abs(current[2] - targets[2]),
            abs(len(selected) - round(len(groups) * targets[0] / sum(len(v) for v in groups.values()))),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_groups = set(selected)
            if score[:3] == (0, 0, 0):
                break

    if not best_groups or len(best_groups) == len(groups):
        raise RuntimeError("Unable to create non-empty, group-disjoint train/val sets.")
    return best_groups


def main() -> None:
    args = parse_args()
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be between 0 and 1.")

    dataset = args.dataset.resolve()
    images_root = dataset / "images"
    labels_root = dataset / "labels"
    manifest_path = dataset / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if any((images_root / split).exists() for split in ("train", "val", "test")):
        raise FileExistsError("Dataset already contains split directories; refusing to split it again.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    if not items:
        raise RuntimeError("Manifest contains no active dataset items.")

    image_by_stem = {
        path.stem: path
        for path in images_root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    label_by_stem = {
        path.stem: path
        for path in labels_root.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    }
    manifest_names = [str(item["name"]) for item in items]
    if len(manifest_names) != len(set(manifest_names)):
        raise RuntimeError("Duplicate active item names were found in manifest.json.")
    manifest_name_set = set(manifest_names)
    if set(image_by_stem) != manifest_name_set:
        raise RuntimeError("Flat images and active manifest items do not match exactly.")
    if set(label_by_stem) != manifest_name_set:
        raise RuntimeError("Flat labels and active manifest items do not match exactly.")

    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    total_objects = 0
    total_empty = 0
    for item in items:
        name = str(item["name"])
        objects = label_object_count(label_by_stem[name])
        item["objects"] = objects
        total_objects += objects
        total_empty += int(objects == 0)
        groups[source_background_group(str(item["background"]))].append(item)

    total_images = len(items)
    targets = (
        round(total_images * args.val_ratio),
        round(total_objects * args.val_ratio),
        round(total_empty * args.val_ratio),
    )
    val_groups = choose_validation_groups(
        groups, targets, args.seed, args.search_trials
    )

    assignment: dict[str, str] = {}
    for group, group_items in groups.items():
        split = "val" if group in val_groups else "train"
        for item in group_items:
            assignment[str(item["name"])] = split

    for root in (images_root, labels_root):
        for split in ("train", "val"):
            (root / split).mkdir(parents=True, exist_ok=False)

    moved: list[tuple[Path, Path]] = []
    try:
        for name in sorted(manifest_name_set):
            split = assignment[name]
            for source, destination in (
                (image_by_stem[name], images_root / split / image_by_stem[name].name),
                (label_by_stem[name], labels_root / split / label_by_stem[name].name),
            ):
                source.replace(destination)
                moved.append((destination, source))
    except Exception:
        for source, destination in reversed(moved):
            if source.exists():
                source.replace(destination)
        for root in (images_root, labels_root):
            for split in ("train", "val"):
                try:
                    (root / split).rmdir()
                except OSError:
                    pass
        raise

    split_summary = {
        split: {"images": 0, "objects": 0, "empty": 0}
        for split in ("train", "val")
    }
    backgrounds_by_split = {split: set() for split in ("train", "val")}
    groups_by_split = {split: set() for split in ("train", "val")}
    for item in items:
        name = str(item["name"])
        split = assignment[name]
        item["split"] = split
        objects = int(item["objects"])
        split_summary[split]["images"] += 1
        split_summary[split]["objects"] += objects
        split_summary[split]["empty"] += int(objects == 0)
        backgrounds_by_split[split].add(str(item["background"]))
        groups_by_split[split].add(source_background_group(str(item["background"])))

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest["split_policy"] = (
        "manual-review-first, source-background-group-disjoint train/val"
    )
    manifest["split_created_at"] = now
    manifest["split_seed"] = args.seed
    manifest["val_ratio"] = args.val_ratio
    manifest["actual_val_ratio"] = round(split_summary["val"]["images"] / total_images, 6)
    manifest["test_ratio"] = 0.0
    manifest["backgrounds_by_split"] = {
        split: len(backgrounds_by_split[split]) for split in ("train", "val")
    }
    manifest["source_background_groups_by_split"] = {
        split: len(groups_by_split[split]) for split in ("train", "val")
    }
    manifest["summary"] = {
        "images": total_images,
        "objects": total_objects,
        "empty": total_empty,
        "train": split_summary["train"]["images"],
        "val": split_summary["val"]["images"],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    data_yaml = "\n".join(
        (
            f"path: {dataset}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: drone",
            "",
        )
    )
    (dataset / "data.yaml").write_text(data_yaml, encoding="utf-8")

    report = {
        "dataset": str(dataset),
        "created_at": now,
        "seed": args.seed,
        "requested_val_ratio": args.val_ratio,
        "actual_val_ratio": manifest["actual_val_ratio"],
        "source_background_group_overlap": [],
        "splits": split_summary,
        "source_background_groups": {
            split: len(groups_by_split[split]) for split in ("train", "val")
        },
        "test_set_created": False,
    }
    (dataset / "split_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
