"""Test D4 on a simulated camera whose focal length, height, tilt and distances are all known.

Usage: python tests/test_d4.py
It draws photos of the checkerboard as that camera would see them, with lens distortion, blur and
noise, then runs the real D4 scripts on them. These are NOT results for the real camera.
"""
import csv
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import d4_1_calibrate  # noqa: E402
import d4_2_floor  # noqa: E402
import d4_4_evaluate  # noqa: E402
from src import geometry as geo  # noqa: E402

W, H = 1920, 1440
K = np.array([[1450.0, 0, 975], [0, 1455.0, 705], [0, 0, 1]])
DIST = np.array([0.09, -0.16, 0.0006, -0.0004])
HEIGHT, TILT, ROLL = 1.20, 25.0, 1.5
RNG = np.random.default_rng(17)


def board_texture(px=60):
    """The printed page: 10 x 7 squares with a one-square white margin."""
    page = np.full((9 * px, 12 * px), 255, np.uint8)
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                page[(r + 1) * px:(r + 2) * px, (c + 1) * px:(c + 2) * px] = 0
    return page, px


def render(R, t):
    """Photo of the board. For every pixel, follow its ray to the board and read the colour there."""
    page, px = board_texture()
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rays = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, DIST).reshape(-1, 2)
    rays = np.column_stack([rays, np.ones(len(rays))])
    depth = (R[:, 2] @ t) / (rays @ R[:, 2])
    on_board = (rays * depth[:, None] - t) @ R
    pos = np.float32((on_board[:, :2] / geo.SQUARE_M + 2) * px - 0.5).reshape(H, W, 2)
    img = cv2.remap(page, pos[..., 0], pos[..., 1], cv2.INTER_AREA, borderValue=140)
    img = cv2.GaussianBlur(img, (0, 0), 0.9) * 0.75 + 25
    return cv2.cvtColor(np.uint8(np.clip(img + RNG.normal(0, 4, img.shape), 0, 255)), cv2.COLOR_GRAY2BGR)


def rotation(x, y, z):
    return cv2.Rodrigues(np.radians([x, 0, 0]))[0] @ cv2.Rodrigues(np.radians([0, y, 0]))[0] @ cv2.Rodrigues(np.radians([0, 0, z]))[0]


def world_to_camera():
    """World axes: x right, y forward, z up, origin on the floor under the camera."""
    t = np.radians(TILT)
    level = np.array([[1, 0, 0], [0, -np.sin(t), -np.cos(t)], [0, np.cos(t), -np.sin(t)]])
    return cv2.Rodrigues(np.radians([0, 0, ROLL]))[0] @ level


def simulate(root):
    (root / "data" / "calibration").mkdir(parents=True)
    (root / "data" / "distance").mkdir()
    centre = np.array([4, 2.5, 0]) * geo.SQUARE_M
    for i in range(15):
        R = rotation(RNG.uniform(-35, 35), RNG.uniform(-35, 35), RNG.uniform(-20, 20))
        z = RNG.uniform(0.38, 0.65)
        middle = np.array([RNG.uniform(-0.2, 0.2) * z, RNG.uniform(-0.15, 0.15) * z, z])
        cv2.imwrite(str(root / "data" / "calibration" / f"cal_{i:02}.jpg"), render(R, middle - R @ centre), [1, 93])

    Rw = world_to_camera()
    cam = np.array([0, 0, HEIGHT])
    board_axes = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float).T  # lying flat on the floor
    corner = np.array([-0.1, 1.45, 0])
    cv2.imwrite(str(root / "data" / "distance" / "floor.jpg"), render(Rw @ board_axes, Rw @ (corner - cam)), [1, 93])

    rows = []
    for d in (1, 1.5, 2, 3, 4, 5):
        for name, angle in (("left", -20), ("ahead", 0), ("right", 20)):
            a = np.radians(angle)
            p = Rw @ (np.array([d * np.sin(a), d * np.cos(a), 0]) - cam)
            (u, v), = cv2.projectPoints(p[None], np.zeros(3), np.zeros(3), K, DIST)[0].reshape(-1, 2)
            if 0 <= u < W and 0 <= v < H:
                u, v = np.array([u, v]) + RNG.normal(0, 3, 2)  # a person clicks about 3 pixels off
                rows.append({"file": f"{name}_{d}m", "object": "point", "true_distance_m": d, "true_direction": name, "u": u, "v": v})
    with open(root / "data" / "distance" / "measurements.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        simulate(root)
        camera = d4_1_calibrate.main(root)
        floor = d4_2_floor.main(root, HEIGHT)
        score = d4_4_evaluate.main(root)
        if "--keep" in sys.argv:
            import shutil
            shutil.copytree(root, sys.argv[-1], dirs_exist_ok=True)

    checks = {
        "focal length within 1%": abs(camera["K"][0, 0] / K[0, 0] - 1) < 0.01,
        "image centre within 10 px": np.abs(camera["K"][:2, 2] - K[:2, 2]).max() < 10,
        "height within 2 cm": abs(floor["height"] - HEIGHT) < 0.02,
        "tilt within 0.5 degrees": abs(floor["tilt_deg"] - TILT) < 0.5,
        "mean distance error under 5%": score["percent"] < 5,
        "every direction correct": score["direction"] == 1,
    }
    level = {"down": np.array([0, np.cos(np.radians(TILT)), np.sin(np.radians(TILT))]), "height": HEIGHT}
    plain = {"K": K, "dist": np.zeros(4)}
    v = 1000
    formula = HEIGHT / np.tan(np.radians(TILT) + np.arctan((v - K[1, 2]) / K[1, 1]))
    checks["level camera matches d = h / tan(theta)"] = abs(geo.locate(K[0, 2], v, plain, level)["distance_m"] - formula) < 1e-3
    checks["point above the horizon gives no distance"] = geo.locate(960, 0, plain, {**level, "down": np.array([0, 1.0, 0])}) is None
    print()
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
