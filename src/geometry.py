"""Camera calibration, camera pose from the floor, distance and direction (CO2).

Steps: 1. calibrate        -> focal length, image centre, lens distortion
       2. floor_from_board -> camera height and tilt, from one photo of the board lying on the floor
       3. locate           -> distance and direction of the point where an object meets the floor
"""
import json
from pathlib import Path

import cv2
import numpy as np

BOARD = (9, 6)       # inner corners of the printed checkerboard (10 x 7 squares)
SQUARE_M = 0.025     # side of one square in metres
LONG_SIDE = 1920     # every photo is resized to this, so calibration and test photos match


def load_photo(path):
    """Read a photo and resize its longer side to 1920 pixels."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"{Path(path).name} cannot be read. Save photos as JPG, not HEIC.")
    s = LONG_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def board_points():
    """Corner positions on the board itself, in metres. The board is flat, so z = 0."""
    pts = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    pts[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_M
    return pts


def find_corners(img):
    """Return the inner corners in pixels (N x 1 x 2), or None if the whole board is not visible."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(grey, BOARD, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
    return np.float32(corners).reshape(-1, 1, 2) if ok else None


# ---------- 1. Calibration ----------
def calibrate(corner_sets, size):
    """Zhang's method. `size` is (width, height). Returns the camera and the error of each photo."""
    obj = [board_points()] * len(corner_sets)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, corner_sets, size, None, None, flags=cv2.CALIB_FIX_K3)
    errors = []
    for corners, r, t in zip(corner_sets, rvecs, tvecs):
        back, _ = cv2.projectPoints(obj[0], r, t, K, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((back - corners) ** 2, axis=2)))))
    return {"K": K, "dist": dist.ravel(), "size": tuple(size), "rms": float(rms)}, errors


# ---------- 2. Pose: where the floor is, seen from the camera ----------
def floor_from_board(corners, camera):
    """The board lies on the floor, so its plane is the floor plane.

    Returns `down` (unit vector towards the floor, in camera axes), camera height and tilt.
    """
    ok, rvec, tvec = cv2.solvePnP(board_points(), corners, camera["K"], camera["dist"])
    if not ok:
        raise ValueError("The board position could not be solved.")
    down = cv2.Rodrigues(rvec)[0][:, 2]          # the board's z axis is perpendicular to the floor
    height = float(down @ tvec.ravel())
    if height < 0:                               # make it point from the camera to the floor
        down, height = -down, -height
    return {"down": down, "height": height, "tilt_deg": float(np.degrees(np.arcsin(down[2])))}


# ---------- 3. Distance and direction ----------
def locate(u, v, camera, floor, ahead_deg=12):
    """Locate the floor point seen at pixel (u, v).

    With a level camera this is the same as d = h / tan(theta). Using the full floor plane also
    handles a camera that is rolled slightly to one side.
    """
    x, y = cv2.undistortPoints(np.float32([[[u, v]]]), camera["K"], camera["dist"]).ravel()
    ray, down = np.array([x, y, 1.0]), floor["down"]
    drop = ray @ down                            # how far the ray falls for each step along it
    if drop <= 1e-6:
        return None                              # at or above the horizon: never meets the floor
    point = ray * floor["height"] / drop
    forward = np.array([0, 0, 1.0]) - down[2] * down
    forward /= np.linalg.norm(forward)
    right = np.cross(down, forward)
    angle = float(np.degrees(np.arctan2(point @ right, point @ forward)))
    side = "ahead" if abs(angle) <= ahead_deg else ("right" if angle > 0 else "left")
    return {"distance_m": float(np.hypot(point @ right, point @ forward)), "angle_deg": angle, "direction": side}


def distance_error_from_tilt(distance, height, tilt_error_deg):
    """Distance the system would report if its tilt were wrong by `tilt_error_deg` degrees."""
    return height / np.tan(np.arctan2(height, distance) - np.radians(tilt_error_deg))


# ---------- Saving ----------
def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}
    Path(path).write_text(json.dumps(clean, indent=2))


def load_json(path):
    if not Path(path).exists():
        raise SystemExit(f"{path} is missing. Run the earlier step first (see D4/D4_Photo_Guide.pdf).")
    data = json.loads(Path(path).read_text())
    return {k: np.array(v) if isinstance(v, list) and k != "size" else v for k, v in data.items()}
