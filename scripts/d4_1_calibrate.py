"""D4 step 1: calibrate the camera from checkerboard photos.

Usage: python scripts/d4_1_calibrate.py
Reads data/calibration/*.jpg. Writes results/camera.json and docs/figures/d4/calibration.jpg
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import geometry as geo  # noqa: E402


def photos_in(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if any(p.suffix.lower() == ".heic" for p in Path(folder).iterdir()):
        print("Note: HEIC photos are skipped. Export them as JPG first.")
    return files


def main(root=ROOT):
    used, corner_sets, size, sample = [], [], None, None
    for path in photos_in(root / "data" / "calibration"):
        img = geo.load_photo(path)
        this = (img.shape[1], img.shape[0])
        if size and this != size:
            print(f"  skipped {path.name}: size {this} differs from {size}. Keep the phone the same way round.")
            continue
        corners = geo.find_corners(img)
        print(f"  {'found  ' if corners is not None else 'NOT found'} {path.name}")
        if corners is not None:
            size = this
            used.append(path.name)
            corner_sets.append(corners)
            sample = sample if sample is not None else (img, corners)
    if len(used) < 8:
        raise SystemExit(f"Only {len(used)} usable photos. At least 8 are needed; 15 is better.")

    camera, errors = geo.calibrate(corner_sets, size)
    geo.save_json(root / "results" / "camera.json", {**camera, "photos": len(used)})
    K = camera["K"]
    print(f"\nPhotos used: {len(used)}\nFocal length: {K[0, 0]:.0f} x {K[1, 1]:.0f} px, image centre: ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
    print(f"Average error: {camera['rms']:.2f} px", "(good)" if camera["rms"] < 1 else "(high: retake blurred photos)")
    worst = int(np.argmax(errors))
    print(f"Worst photo: {used[worst]} ({errors[worst]:.2f} px)")

    img, corners = sample
    drawn = cv2.drawChessboardCorners(img.copy(), geo.BOARD, corners, True)
    out = root / "docs" / "figures" / "d4"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "calibration.jpg"), np.hstack([drawn, cv2.undistort(img, K, camera["dist"])]))
    return camera


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
