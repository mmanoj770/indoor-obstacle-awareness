"""Corners, SIFT and ORB features, matching, and PCA on descriptors (CO1)."""
import cv2
import numpy as np


def harris(grey, n=150):
    return cv2.goodFeaturesToTrack(grey, n, 0.01, 8, useHarrisDetector=True, k=0.04)


def shi_tomasi(grey, n=150):
    return cv2.goodFeaturesToTrack(grey, n, 0.01, 8)


def detect(grey, kind, n=1000):
    """Return keypoints and descriptors from 'SIFT' or 'ORB'."""
    det = cv2.SIFT_create(n) if kind == "SIFT" else cv2.ORB_create(n)
    return det.detectAndCompute(grey, None)


def match(d1, d2, kind, ratio=0.75):
    """Lowe's ratio test: keep a match only if it is clearly better than the second best."""
    norm = cv2.NORM_HAMMING if kind == "ORB" else cv2.NORM_L2  # ORB descriptors are binary
    pairs = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    return [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]


def second_view(img, angle=15, scale=0.8):
    """Rotate and shrink an image. The matrix H is known, so every match can be checked."""
    h, w = img.shape[:2]
    H = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale), [0, 0, 1]])
    return cv2.warpPerspective(img, H, (w, h)), H


def correct_matches(k1, k2, matches, H, tol=3.0):
    """A match is correct if H sends the first point to within `tol` pixels of the second."""
    if not matches:
        return np.zeros(0, bool)
    a = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    b = np.float32([k2[m.trainIdx].pt for m in matches])
    return np.linalg.norm(cv2.perspectiveTransform(a, H).reshape(-1, 2) - b, axis=1) < tol


class PCA:
    """Principal component analysis: keep the directions in which the data varies most."""

    def fit(self, x):
        self.mean = x.mean(0)
        values, vectors = np.linalg.eigh(np.cov((x - self.mean).T))
        order = np.argsort(values)[::-1]
        self.ratio, self.axes = values[order] / values.sum(), vectors[:, order]
        return self

    def transform(self, x, k):
        return np.float32((x - self.mean) @ self.axes[:, :k])
