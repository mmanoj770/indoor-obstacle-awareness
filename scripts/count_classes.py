"""Count our indoor classes in the official Open Images validation and test labels.

Usage: python scripts/count_classes.py   (reads about 100 MB from Google, saves nothing)
An image counts as indoor-relevant if it has at least one class other than Person.
"""
import csv
import io
import time
import urllib.request
from collections import Counter, defaultdict

BASE = "https://storage.googleapis.com/openimages/"
CLASSES = {
    "Person": ["Person", "Man", "Woman", "Boy", "Girl"],
    "Chair": ["Chair"],
    "Table": ["Table", "Desk", "Coffee table", "Kitchen & dining room table"],
    "Couch": ["Couch", "Sofa bed", "Loveseat", "Studio couch"],
    "Bed": ["Bed"],
    "Door": ["Door"],
    "Stairs": ["Stairs"],
    "Cabinet": ["Cabinetry", "Cupboard", "Filing cabinet", "Chest of drawers",
                "Bathroom cabinet", "Wardrobe"],
}


def read(path, tries=4):
    for attempt in range(tries):
        try:
            data = urllib.request.urlopen(BASE + path, timeout=30).read()
            return io.StringIO(data.decode("utf8"))
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2)


def main():
    label_id = {row[1]: row[0] for row in csv.reader(read("v7/oidv7-class-descriptions-boxable.csv"))}
    to_class = {label_id[name]: ours for ours, names in CLASSES.items() for name in names}

    boxes, images, total = Counter(), Counter(), 0
    for split in ("validation", "test"):
        per_image, seen = defaultdict(Counter), set()
        for r in csv.DictReader(read(f"v5/{split}-annotations-bbox.csv")):
            ours = to_class.get(r["LabelName"])
            key = (r["ImageID"], ours, r["XMin"], r["YMin"], r["XMax"], r["YMax"])
            if ours and key not in seen:  # skip the same box labelled twice, e.g. Table and Desk
                seen.add(key)
                per_image[r["ImageID"]][ours] += 1
        for counts in per_image.values():
            if set(counts) != {"Person"}:
                total += 1
                boxes.update(counts)
                images.update(counts.keys())

    print(f"{'class':10}{'images':>8}{'boxes':>8}")
    for name in CLASSES:
        print(f"{name:10}{images[name]:8}{boxes[name]:8}")
    print("images with at least one class other than Person:", total)


if __name__ == "__main__":
    main()
