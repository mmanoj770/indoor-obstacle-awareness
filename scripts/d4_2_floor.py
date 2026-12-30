"""D4 step 2: find the camera height and tilt from one photo of the board lying on the floor.

Usage: python scripts/d4_2_floor.py --tape-height 1.20
Reads data/distance/floor.jpg and results/camera.json. Writes results/floor.json
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import geometry as geo  # noqa: E402


def main(root=ROOT, tape_height=None):
    camera = geo.load_json(root / "results" / "camera.json")
    img = geo.load_photo(root / "data" / "distance" / "floor.jpg")
    if (img.shape[1], img.shape[0]) != tuple(camera["size"]):
        raise SystemExit("floor.jpg has a different shape from the calibration photos. Keep the phone the same way round.")
    corners = geo.find_corners(img)
    if corners is None:
        raise SystemExit("The whole board is not visible in floor.jpg. Move it closer, improve the light and retake it.")
    floor = geo.floor_from_board(corners, camera)
    print(f"Camera height: {floor['height']:.3f} m, tilt: {floor['tilt_deg']:.1f} degrees down")
    if tape_height:
        floor["tape_height"] = tape_height
        gap = abs(floor["height"] - tape_height) * 100
        print(f"Tape height:   {tape_height:.3f} m, difference {gap:.1f} cm", "(good)" if gap <= 3 else "(check the print size and the tape)")
    geo.save_json(root / "results" / "floor.json", floor)
    return floor


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tape-height", type=float, help="lens height above the floor measured with a tape, in metres")
    main(tape_height=ap.parse_args().tape_height)
