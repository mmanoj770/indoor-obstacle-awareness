"""Draw the Open Images ground-truth boxes on the sample photos and save one grid figure.

Usage: python scripts/draw_samples.py
Reads:  data/samples/*.jpg and data/samples/labels.csv
Writes: docs/figures/dataset_samples.jpg
"""
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
CELL = (640, 440)  # width and height of one photo in the grid
COLOURS = {
    "Chair": "#E4572E", "Table": "#1F77B4", "Couch": "#8E44AD", "Bed": "#C2185B",
    "Door": "#1E8449", "Stairs": "#B7950B", "Cabinet": "#00838F", "Person": "#37474F",
}


def load_labels():
    """Return {image_id: [(class, xmin, ymin, xmax, ymax), ...]} with coordinates from 0 to 1."""
    labels = defaultdict(list)
    with open(SAMPLES / "labels.csv", newline="") as f:
        for r in csv.DictReader(f):
            box = [float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
            labels[r["image_id"]].append((r["class"], *box))
    return labels


def draw(image_id, boxes):
    img = ImageOps.contain(Image.open(SAMPLES / f"{image_id}.jpg").convert("RGB"), CELL)
    pen = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    w, h = img.size
    for name, x1, y1, x2, y2 in boxes:
        pen.rectangle([x1 * w, y1 * h, x2 * w - 1, y2 * h - 1], outline=COLOURS[name], width=3)
    for name, x1, y1, _, _ in boxes:  # labels last, so boxes never cover them
        tw = pen.textlength(name, font=font)
        x, y = min(x1 * w, w - tw - 8), y1 * h
        pen.rectangle([x, y, x + tw + 8, y + 30], fill=COLOURS[name])
        pen.text((x + 4, y + 1), name, fill="white", font=font)
    cell = Image.new("RGB", CELL, "white")
    cell.paste(img, ((CELL[0] - w) // 2, (CELL[1] - h) // 2))
    return cell


def main():
    labels = load_labels()
    gap, cols = 14, 3
    rows = -(-len(labels) // cols)
    grid = Image.new("RGB", (cols * CELL[0] + (cols - 1) * gap, rows * CELL[1] + (rows - 1) * gap), "white")
    for i, (image_id, boxes) in enumerate(labels.items()):
        cell = draw(image_id, boxes)
        pen = ImageDraw.Draw(cell)
        pen.rectangle([CELL[0] - 40, 0, CELL[0], 38], fill="#1B2A4A")
        pen.text((CELL[0] - 28, 4), "ABCDEF"[i], fill="white", font=ImageFont.load_default(size=26))
        grid.paste(cell, ((i % cols) * (CELL[0] + gap), (i // cols) * (CELL[1] + gap)))
    out = ROOT / "docs" / "figures" / "dataset_samples.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out, quality=88)
    print("saved", out)


if __name__ == "__main__":
    main()
