#!/usr/bin/env python3
"""Generate a YOLO dataset with hybrid Poisson image blending."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
DEFAULT_BACKGROUNDS = ROOT / "backgrounds" / "m0_res0_static_yolo_640"
DEFAULT_IMAGES = ROOT / "foreground" / "images"
DEFAULT_MASKS = ROOT / "foreground" / "masks_sam_prompted"
DEFAULT_OUTPUT = ROOT / "output" / "drone_poisson_15000"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ForegroundPair:
    name: str
    image_path: Path
    mask_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use OpenCV seamlessClone to blend drone foregrounds into backgrounds."
    )
    parser.add_argument("--backgrounds", type=Path, default=DEFAULT_BACKGROUNDS)
    parser.add_argument("--foregrounds", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--masks", type=Path, default=DEFAULT_MASKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--total",
        type=int,
        default=15000,
        help="Number of images to generate; 0 generates one image per background.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    split_mode = parser.add_mutually_exclusive_group()
    split_mode.add_argument(
        "--no-split",
        dest="no_split",
        action="store_true",
        default=True,
        help="Write a flat images/ and labels/ data pool without train/val/test.",
    )
    split_mode.add_argument(
        "--split",
        dest="no_split",
        action="store_false",
        help="Create source-group-disjoint train/val folders (and test only if requested).",
    )
    parser.add_argument("--empty-ratio", type=float, default=0.15)
    parser.add_argument("--min-objects", type=int, default=1)
    parser.add_argument("--max-objects", type=int, default=3)
    parser.add_argument("--min-width-ratio", type=float, default=0.035)
    parser.add_argument("--max-width-ratio", type=float, default=0.20)
    parser.add_argument("--min-gap", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument(
        "--clone-mode",
        choices=("mixed", "normal"),
        default="mixed",
        help="Poisson guidance field used by seamlessClone.",
    )
    parser.add_argument("--clean", action="store_true", help="Replace an existing output directory.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep completed image/label pairs and generate only missing samples.",
    )
    return parser.parse_args()


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def foreground_pairs(image_dir: Path, mask_dir: Path) -> list[ForegroundPair]:
    images = {path.stem: path for path in image_files(image_dir)}
    masks = {path.stem: path for path in image_files(mask_dir)}
    names = sorted(images.keys() & masks.keys())
    if not names:
        raise RuntimeError("No matching foreground/mask pairs were found.")
    return [ForegroundPair(name, images[name], masks[name]) for name in names]


@lru_cache(maxsize=128)
def load_pair(image_path: str, mask_path: str) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise RuntimeError(f"Unable to read foreground pair: {image_path}, {mask_path}")
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return image, mask


def tight_crop(image: np.ndarray, mask: np.ndarray, pad: int = 4) -> tuple[np.ndarray, np.ndarray] | None:
    binary = (mask > 127).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    ys, xs = np.where(binary > 0)
    if len(xs) < 20:
        return None
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(image.shape[1], int(xs.max()) + pad + 1)
    y2 = min(image.shape[0], int(ys.max()) + pad + 1)
    return image[y1:y2, x1:x2], binary[y1:y2, x1:x2]


def rotate(image: np.ndarray, mask: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray] | None:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = max(1, int(height * sine + width * cosine))
    new_height = max(1, int(height * cosine + width * sine))
    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    rotated_image = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    rotated_mask = cv2.warpAffine(
        mask,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return tight_crop(rotated_image, rotated_mask, pad=2)


def color_match_lab(
    foreground: np.ndarray,
    mask: np.ndarray,
    background_patch: np.ndarray,
    strength: float = 0.55,
) -> np.ndarray:
    region = mask > 127
    if np.count_nonzero(region) < 20:
        return foreground
    fg_lab = cv2.cvtColor(foreground, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(background_patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg_pixels = fg_lab[region]
    bg_pixels = bg_lab.reshape(-1, 3)
    fg_mean = fg_pixels.mean(axis=0)
    fg_std = np.maximum(fg_pixels.std(axis=0), 3.0)
    bg_mean = bg_pixels.mean(axis=0)
    bg_std = np.maximum(bg_pixels.std(axis=0), 3.0)
    adjusted = (fg_lab - fg_mean) / fg_std * bg_std + bg_mean
    matched = fg_lab * (1.0 - strength) + adjusted * strength
    return cv2.cvtColor(np.clip(matched, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def augment_appearance(
    image: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the paper's pose and illumination perturbations before blending."""
    if rng.random() < 0.5:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)

    gain = rng.uniform(0.72, 1.28)
    gamma = rng.uniform(0.85, 1.18)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= rng.uniform(0.82, 1.18)
    hsv[:, :, 2] = 255.0 * np.power(np.clip(hsv[:, :, 2] * gain / 255.0, 0.0, 1.0), gamma)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    return image, mask


def poisson_paste(
    background: np.ndarray,
    foreground: np.ndarray,
    mask: np.ndarray,
    x: int,
    y: int,
    clone_flag: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    height, width = foreground.shape[:2]
    patch = background[y : y + height, x : x + width]
    if patch.shape[:2] != (height, width):
        return None

    binary = (mask > 127).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.erode(binary, kernel, iterations=1)
    if np.count_nonzero(binary) < 20:
        return None

    matched = color_match_lab(foreground, binary, patch)
    center = (x + width // 2, y + height // 2)
    # Build all support masks before seamlessClone. Some OpenCV builds mutate the
    # mask buffer while preparing the Poisson solver ROI.
    support = cv2.dilate(binary, kernel, iterations=2)
    support = cv2.GaussianBlur(support, (7, 7), 0).astype(np.float32) / 255.0
    core = cv2.erode(binary, kernel, iterations=1)
    core = cv2.GaussianBlur(core, (5, 5), 0).astype(np.float32) / 255.0
    core *= 0.65
    try:
        poisson_result = cv2.seamlessClone(matched, background, binary.copy(), center, clone_flag)
    except cv2.error:
        return None

    # seamlessClone can modify its rectangular solver ROI even outside an irregular
    # mask. Restrict that result to a softly dilated object support to prevent a
    # visible rectangular color cast on flat sky backgrounds.
    poisson_roi = poisson_result[y : y + height, x : x + width].astype(np.float32)
    original_patch = patch.astype(np.float32)
    restricted = poisson_roi * support[:, :, None] + original_patch * (1.0 - support[:, :, None])

    # Restore part of the confident core: pure Poisson cloning can erase tiny drones.
    restored = matched.astype(np.float32) * core[:, :, None] + restricted * (1.0 - core[:, :, None])
    blended = background.copy()
    blended[y : y + height, x : x + width] = np.clip(restored, 0, 255).astype(np.uint8)

    ys, xs = np.where(binary > 0)
    box = (x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1)
    return blended, box


def boxes_too_close(a: tuple[int, int, int, int], b: tuple[int, int, int, int], gap: int) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 + gap <= bx1 or bx2 + gap <= ax1 or ay2 + gap <= by1 or by2 + gap <= ay1)


def yolo_label(width: int, height: int, box: tuple[int, int, int, int]) -> str:
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2.0 / width
    center_y = (y1 + y2) / 2.0 / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"


def synthesize(
    background: np.ndarray,
    pairs: list[ForegroundPair],
    args: argparse.Namespace,
    rng: random.Random,
    clone_flag: int,
) -> tuple[np.ndarray, list[str], list[str]]:
    result = background.copy()
    bg_height, bg_width = result.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    labels: list[str] = []
    sources: list[str] = []
    if rng.random() < args.empty_ratio:
        return result, labels, sources

    object_count = rng.randint(args.min_objects, args.max_objects)
    reference_size = min(bg_width, bg_height)
    for _ in range(object_count):
        for _attempt in range(80):
            pair = rng.choice(pairs)
            image, mask = load_pair(str(pair.image_path), str(pair.mask_path))
            transformed = tight_crop(image, mask)
            if transformed is None:
                continue
            transformed = rotate(*transformed, angle=rng.uniform(-18.0, 18.0))
            if transformed is None:
                continue
            foreground, fg_mask = transformed
            foreground, fg_mask = augment_appearance(foreground, fg_mask, rng)

            ratio = rng.triangular(args.min_width_ratio, args.max_width_ratio, 0.075)
            target_width = max(12, int(reference_size * ratio))
            target_height = max(1, round(foreground.shape[0] * target_width / foreground.shape[1]))
            if target_width >= bg_width or target_height >= bg_height or target_height < 8:
                continue
            foreground = cv2.resize(foreground, (target_width, target_height), interpolation=cv2.INTER_AREA)
            fg_mask = cv2.resize(fg_mask, (target_width, target_height), interpolation=cv2.INTER_NEAREST)

            x = rng.randint(0, bg_width - target_width)
            y = rng.randint(0, bg_height - target_height)
            candidate = (x, y, x + target_width, y + target_height)
            if any(boxes_too_close(candidate, old, args.min_gap) for old in boxes):
                continue
            pasted = poisson_paste(result, foreground, fg_mask, x, y, clone_flag)
            if pasted is None:
                continue
            result, box = pasted
            boxes.append(box)
            labels.append(yolo_label(bg_width, bg_height, box))
            sources.append(pair.name)
            break
    return result, labels, sources


def validate_args(args: argparse.Namespace) -> None:
    if args.total < 0:
        raise ValueError("--total must be zero or positive.")
    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be in [0, 1).")
    if not 0.0 <= args.test_ratio < 1.0:
        raise ValueError("--test-ratio must be in [0, 1).")
    if args.val_ratio + args.test_ratio >= 1.0:
        raise ValueError("--val-ratio + --test-ratio must be less than 1.")
    if not 0.0 <= args.empty_ratio <= 1.0:
        raise ValueError("--empty-ratio must be in [0, 1].")
    if args.min_objects < 1 or args.max_objects < args.min_objects:
        raise ValueError("Object count range is invalid.")
    if not 0.0 < args.min_width_ratio <= args.max_width_ratio < 1.0:
        raise ValueError("Width ratio range is invalid.")
    if args.clean and args.resume:
        raise ValueError("--clean and --resume cannot be used together.")


def prepare_output(output: Path, args: argparse.Namespace) -> None:
    output = output.resolve()
    protected = {ROOT.resolve(), args.backgrounds.resolve(), args.foregrounds.resolve(), args.masks.resolve()}
    if output in protected:
        raise ValueError(f"Refusing to use a source directory as output: {output}")
    if output.exists():
        if args.resume:
            pass
        elif not args.clean:
            raise FileExistsError(f"Output exists; pass --clean to replace it: {output}")
        else:
            shutil.rmtree(output)
    if args.no_split:
        (output / "images").mkdir(parents=True, exist_ok=True)
        (output / "labels").mkdir(parents=True, exist_ok=True)
    else:
        splits = ["train"]
        if args.val_ratio > 0:
            splits.append("val")
        if args.test_ratio > 0:
            splits.append("test")
        for split in splits:
            (output / "images" / split).mkdir(parents=True, exist_ok=True)
            (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_dataset_config(output: Path, splits: tuple[str, ...]) -> None:
    lines = [f"path: {output.resolve()}", "train: images/train"]
    if "val" in splits:
        lines.append("val: images/val")
    if "test" in splits:
        lines.append("test: images/test")
    lines.extend(("names:", "  0: drone"))
    (output / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def background_splits(
    backgrounds: list[Path],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[Path], dict[Path, str]]:
    """Keep all overlapping tiles from one source background in one split."""
    grouped: dict[str, list[Path]] = {}
    for path in backgrounds:
        match = re.match(r"static_yolo\d+_s(\d+)_t\d+_x\d+_y\d+", path.stem)
        group = f"source_{match.group(1)}" if match else str(path.resolve())
        grouped.setdefault(group, []).append(path)

    split_order = list(grouped)
    split_rng = random.Random(seed ^ 0x5A17C0DE)
    split_rng.shuffle(split_order)

    test_count = round(len(split_order) * test_ratio)
    val_count = round(len(split_order) * val_ratio)
    if test_ratio > 0 and test_count == 0:
        test_count = 1
    if val_ratio > 0 and val_count == 0:
        val_count = 1
    if test_count + val_count >= len(split_order):
        raise ValueError("Not enough backgrounds for the requested validation/test split.")

    split_by_background: dict[Path, str] = {}
    for index, group in enumerate(split_order):
        if index < test_count:
            split = "test"
        elif index < test_count + val_count:
            split = "val"
        else:
            split = "train"
        for path in grouped[group]:
            split_by_background[path] = split

    generation_order = list(backgrounds)
    generation_rng = random.Random(seed ^ 0xA11CE880)
    generation_rng.shuffle(generation_order)
    return generation_order, split_by_background


def background_source_group(path: Path) -> str:
    match = re.match(r"static_yolo\d+_s(\d+)_t\d+_x\d+_y\d+", path.stem)
    return f"source_{match.group(1)}" if match else str(path.resolve())


def main() -> None:
    args = parse_args()
    validate_args(args)
    backgrounds = image_files(args.backgrounds)
    pairs = foreground_pairs(args.foregrounds, args.masks)
    if not backgrounds:
        raise RuntimeError("No background images were found.")
    total = args.total or len(backgrounds)
    prepare_output(args.output, args)

    np.random.seed(args.seed)
    if args.no_split:
        ordered_backgrounds, _ = background_splits(
            backgrounds,
            val_ratio=0.0,
            test_ratio=0.0,
            seed=args.seed,
        )
        split_by_background = {path: "all" for path in backgrounds}
        active_splits = ("all",)
    else:
        ordered_backgrounds, split_by_background = background_splits(
            backgrounds,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        active_splits = tuple(
            split
            for split, enabled in (
                ("train", True),
                ("val", args.val_ratio > 0),
                ("test", args.test_ratio > 0),
            )
            if enabled
        )
    clone_flag = cv2.MIXED_CLONE if args.clone_mode == "mixed" else cv2.NORMAL_CLONE
    manifest = []
    summary = {
        "images": total,
        "empty": 0,
        "objects": 0,
        "resumed": 0,
    }
    summary.update({split: 0 for split in active_splits})

    for index in tqdm(range(total), desc="Poisson blending"):
        background_path = ordered_backgrounds[index % len(ordered_backgrounds)]
        split = split_by_background[background_path]
        name = f"{index:06d}"
        if args.no_split:
            image_path = args.output / "images" / f"{name}.jpg"
            label_path = args.output / "labels" / f"{name}.txt"
        else:
            image_path = args.output / "images" / split / f"{name}.jpg"
            label_path = args.output / "labels" / split / f"{name}.txt"

        if args.resume and image_path.is_file() and label_path.is_file():
            labels = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line]
            summary[split] += 1
            summary["objects"] += len(labels)
            summary["empty"] += int(not labels)
            summary["resumed"] += 1
            manifest.append(
                {
                    "name": name,
                    "split": split,
                    "background": background_path.name,
                    "foregrounds": [],
                    "objects": len(labels),
                    "resumed": True,
                }
            )
            continue

        background = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
        if background is None:
            raise RuntimeError(f"Unable to read background: {background_path}")
        rng = random.Random(args.seed + index * 1_000_003)
        image, labels, sources = synthesize(background, pairs, args, rng, clone_flag)
        if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 93]):
            raise RuntimeError(f"Unable to write image: {image_path}")
        label_path.write_text("\n".join(labels), encoding="utf-8")
        summary[split] += 1
        summary["objects"] += len(labels)
        summary["empty"] += int(not labels)
        manifest.append(
            {
                "name": name,
                "split": split,
                "background": background_path.name,
                "foregrounds": sources,
                "objects": len(labels),
            }
        )

    if not args.no_split:
        write_dataset_config(args.output, active_splits)
    metadata = {
        "method": f"Lab color matching + OpenCV {args.clone_mode.upper()}_CLONE + core restoration",
        "seed": args.seed,
        "split_policy": (
            "unsplit data pool"
            if args.no_split
            else "source-background-group-disjoint train/val/test as configured"
        ),
        "val_ratio": 0.0 if args.no_split else args.val_ratio,
        "test_ratio": 0.0 if args.no_split else args.test_ratio,
        "background_count": len(backgrounds),
        "source_background_group_count": len(
            {background_source_group(path) for path in backgrounds}
        ),
        "backgrounds_by_split": {
            split: sum(value == split for value in split_by_background.values())
            for split in active_splits
        },
        "source_background_groups_by_split": {
            split: len(
                {
                    background_source_group(path)
                    for path, value in split_by_background.items()
                    if value == split
                }
            )
            for split in active_splits
        },
        "foreground_pair_count": len(pairs),
        "summary": summary,
        "items": manifest,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
