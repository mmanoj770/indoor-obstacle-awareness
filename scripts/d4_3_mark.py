"""D4 step 3: click the point where each object touches the floor.

Usage: python scripts/d4_3_mark.py
Reads data/distance/measurements.csv (file, object, true_distance_m, true_direction).
Adds the clicked pixel (u, v) to each row. In D5 the detector's box will replace this click.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import geometry as geo  # noqa: E402

FIELDS = ["file", "object", "true_distance_m", "true_direction", "u", "v"]


def main():
    import matplotlib.pyplot as plt

    table = ROOT / "data" / "distance" / "measurements.csv"
    rows = list(csv.DictReader(open(table, newline="")))
    for row in rows:
        if row.get("u"):
            continue  # already marked; clear u and v in the CSV to mark it again
        img = geo.load_photo(table.parent / row["file"])
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(img[..., ::-1])
        ax.set_title(f"{row['file']}: click where the {row['object']} touches the floor, at the point you taped to")
        ax.axis("off")
        click = plt.ginput(1, timeout=0)
        plt.close(fig)
        if not click:
            break
        row["u"], row["v"] = (round(c, 1) for c in click[0])
        with open(table, "w", newline="") as f:  # save after every click, so nothing is lost
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(row["file"], row["object"], row["u"], row["v"])


if __name__ == "__main__":
    main()
