from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "foreground" / "images"
MASK_DIR = ROOT / "foreground" / "masks_sam_prompted"
OUTPUT = ROOT / "output" / "figures" / "sam_candidate_sheet.png"

IDS = [
    "00161", "00507", "02606", "02992", "02043", "00926",
    "01908", "01024", "02289", "02685", "01127", "01174",
    "03044", "01474", "01652", "00800", "00325", "02660",
]


def font(size: int):
    path = "/System/Library/Fonts/STHeiti Medium.ttc"
    return ImageFont.truetype(path, size)


def fit(im: Image.Image, size: tuple[int, int]) -> Image.Image:
    result = Image.new("RGB", size, "white")
    copy = im.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    result.paste(copy, ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2))
    return result


def find_image(stem: str) -> Path:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = IMAGE_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(stem)


def main():
    cell_w, cell_h = 520, 400
    canvas = Image.new("RGB", (cell_w * 3, cell_h * 6), "white")
    draw = ImageDraw.Draw(canvas)
    for index, stem in enumerate(IDS):
        image = Image.open(find_image(stem)).convert("RGB")
        mask = Image.open(MASK_DIR / f"{stem}.png").convert("L")
        mask = mask.point(lambda p: 255 if p >= 128 else 0)
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)

        bbox = mask.getbbox()
        if not bbox:
            continue
        x0, y0, x1, y1 = bbox
        pad = max(12, int(max(x1 - x0, y1 - y0) * 0.16))
        crop_box = (
            max(0, x0 - pad), max(0, y0 - pad),
            min(image.width, x1 + pad), min(image.height, y1 + pad),
        )
        crop = image.crop(crop_box)
        crop_mask = mask.crop(crop_box)
        checker = Image.new("RGB", crop.size, (242, 244, 247))
        cutout = Image.composite(crop, checker, crop_mask)
        tile = fit(cutout, (cell_w - 24, cell_h - 56))

        col, row = index % 3, index // 3
        ox, oy = col * cell_w, row * cell_h
        canvas.paste(tile, (ox + 12, oy + 10))
        draw.text((ox + cell_w // 2, oy + cell_h - 34), stem,
                  fill=(25, 25, 25), font=font(24), anchor="mm")
        draw.rectangle((ox, oy, ox + cell_w - 1, oy + cell_h - 1),
                       outline=(215, 218, 222), width=2)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT, quality=95)
    print(OUTPUT)


if __name__ == "__main__":
    main()
