import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "foreground" / "images"
MASK_DIR = ROOT / "foreground" / "masks_sam_prompted"
OUTPUT_DIR = ROOT / "output" / "figures"
OUTPUT = OUTPUT_DIR / "sam_foreground_extraction_process.png"

MAIN_ID = "00161"
LIBRARY_IDS = ["00507", "02606", "02992", "00926", "02685", "01127"]

CANVAS_W, CANVAS_H = 3400, 900
MARGIN_X, GAP = 50, 35
PANEL_W = (CANVAS_W - 2 * MARGIN_X - 4 * GAP) // 5
IMAGE_TOP, IMAGE_H = 62, 600
CAPTION_Y = 720


def load_font(size: int, medium: bool = False) -> ImageFont.FreeTypeFont:
    weight = "Medium" if medium else "Light"
    return ImageFont.truetype(f"/System/Library/Fonts/STHeiti {weight}.ttc", size)


def find_image(stem: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = IMAGE_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"找不到前景原图：{stem}")


def load_pair(stem: str) -> tuple[Image.Image, Image.Image]:
    image = Image.open(find_image(stem)).convert("RGB")
    mask = Image.open(MASK_DIR / f"{stem}.png").convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    mask = mask.point(lambda value: 255 if value >= 128 else 0)
    return image, mask


def contain(
    image: Image.Image,
    size: tuple[int, int],
    background=(255, 255, 255),
    max_upscale: float | None = None,
) -> Image.Image:
    result = Image.new("RGB", size, background)
    copy = image.convert("RGB")
    scale = min(size[0] / copy.width, size[1] / copy.height)
    if max_upscale is not None:
        scale = min(scale, max_upscale)
    resized_size = (max(1, round(copy.width * scale)), max(1, round(copy.height * scale)))
    copy = copy.resize(resized_size, Image.Resampling.LANCZOS)
    result.paste(copy, ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2))
    return result


def checkerboard(size: tuple[int, int], block: int = 24) -> Image.Image:
    board = Image.new("RGB", size, (246, 247, 249))
    draw = ImageDraw.Draw(board)
    for y in range(0, size[1], block):
        for x in range(0, size[0], block):
            if (x // block + y // block) % 2:
                draw.rectangle((x, y, min(x + block - 1, size[0] - 1),
                                min(y + block - 1, size[1] - 1)), fill=(232, 235, 239))
    return board


def extracted_crop(image: Image.Image, mask: Image.Image, padding_ratio: float = 0.14) -> Image.Image:
    bbox = mask.getbbox()
    if not bbox:
        return Image.new("RGB", (100, 100), "white")
    x0, y0, x1, y1 = bbox
    padding = max(8, round(max(x1 - x0, y1 - y0) * padding_ratio))
    crop_box = (
        max(0, x0 - padding), max(0, y0 - padding),
        min(image.width, x1 + padding), min(image.height, y1 + padding),
    )
    image_crop = image.crop(crop_box)
    mask_crop = mask.crop(crop_box)
    return Image.composite(image_crop, checkerboard(image_crop.size), mask_crop)


def prompt_visual(image: Image.Image, mask: Image.Image) -> Image.Image:
    result = image.copy()
    bbox = mask.getbbox()
    if not bbox:
        return result
    x0, y0, x1, y1 = bbox
    padding = max(6, round(max(x1 - x0, y1 - y0) * 0.055))
    x0, y0 = max(2, x0 - padding), max(2, y0 - padding)
    x1, y1 = min(image.width - 3, x1 + padding), min(image.height - 3, y1 + padding)
    draw = ImageDraw.Draw(result)
    width = max(3, round(image.width / 150))
    draw.rectangle((x0, y0, x1, y1), outline=(16, 185, 92), width=width)
    return result


def mask_visual(mask: Image.Image) -> Image.Image:
    return Image.merge("RGB", (mask, mask, mask))


def library_panel(size: tuple[int, int]) -> Image.Image:
    panel = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(panel)
    cols, rows = 2, 3
    inner_gap = 12
    tile_w = (size[0] - inner_gap) // cols
    tile_h = (size[1] - inner_gap * 2) // rows
    for idx, stem in enumerate(LIBRARY_IDS):
        image, mask = load_pair(stem)
        cutout = extracted_crop(image, mask, padding_ratio=0.18)
        tile = contain(cutout, (tile_w, tile_h), (247, 248, 250))
        col, row = idx % cols, idx // cols
        x = col * (tile_w + inner_gap)
        y = row * (tile_h + inner_gap)
        panel.paste(tile, (x, y))
        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1),
                       outline=(221, 224, 228), width=2)
    return panel


def draw_centered_caption(draw: ImageDraw.ImageDraw, center_x: int, lines: list[str]):
    first_font = load_font(39, medium=True)
    second_font = load_font(31)
    if len(lines) == 1:
        draw.text((center_x, CAPTION_Y + 30), lines[0], font=first_font,
                  fill=(20, 20, 20), anchor="mm")
        return
    draw.text((center_x, CAPTION_Y), lines[0], font=first_font,
              fill=(20, 20, 20), anchor="mm")
    draw.text((center_x, CAPTION_Y + 58), lines[1], font=second_font,
              fill=(45, 45, 45), anchor="mm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the SAM foreground construction figure.")
    parser.add_argument("--main-id", default=MAIN_ID, help="Foreground image and mask stem.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    image, mask = load_pair(args.main_id)
    extracted = extracted_crop(image, mask)
    panels = [
        contain(image, (PANEL_W, IMAGE_H)),
        contain(prompt_visual(image, mask), (PANEL_W, IMAGE_H)),
        contain(mask_visual(mask), (PANEL_W, IMAGE_H)),
        contain(extracted, (PANEL_W, IMAGE_H), (247, 248, 250), max_upscale=4.0),
        library_panel((PANEL_W, IMAGE_H)),
    ]
    captions = [
        ["（a）公开无人机原始图像"],
        ["（b）无人机区域框提示"],
        ["（c）SAM 生成的前景掩膜"],
        ["（d）分离后的无人机前景"],
        ["（e）人工筛选后的前景素材库"],
    ]

    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (panel, caption) in enumerate(zip(panels, captions)):
        x = MARGIN_X + idx * (PANEL_W + GAP)
        canvas.paste(panel, (x, IMAGE_TOP))
        draw.rectangle((x, IMAGE_TOP, x + PANEL_W - 1, IMAGE_TOP + IMAGE_H - 1),
                       outline=(218, 221, 225), width=2)
        draw_centered_caption(draw, x + PANEL_W // 2, caption)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, dpi=(300, 300), quality=96)
    print(args.output)


if __name__ == "__main__":
    main()
