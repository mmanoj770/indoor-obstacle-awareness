"""Image formation, filtering, contrast, edges, thresholding and morphology (CO1).

All images are OpenCV BGR uint8 arrays unless a function says "grey".
"""
import cv2
import numpy as np


# ---------- Image formation: imitate what a cheap camera records ----------
def make_dim(img, exposure=0.15):
    """Reduce the light reaching the sensor. Pixel values are gamma-coded, so convert to linear first."""
    linear = (img / 255.0) ** 2.2
    return np.uint8(np.clip((linear * exposure) ** (1 / 2.2), 0, 1) * 255)


def add_gaussian_noise(img, sigma=20, seed=17):
    """Sensor noise: a small random change at every pixel."""
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.uint8(np.clip(img + noise, 0, 255))


def add_salt_pepper(img, amount=0.04, seed=17):
    """Faulty pixels: a few pixels turn fully black or fully white."""
    r = np.random.default_rng(seed).random(img.shape[:2])
    out = img.copy()
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


# ---------- Filtering ----------
FILTERS = {
    "Gaussian": lambda im: cv2.GaussianBlur(im, (5, 5), 0),
    "Median": lambda im: cv2.medianBlur(im, 5),
    "Bilateral": lambda im: cv2.bilateralFilter(im, 9, 60, 60),
    "Non-local means": lambda im: cv2.fastNlMeansDenoisingColored(im, None, 10, 10, 7, 21),
}


# ---------- Contrast: change brightness only, so colours do not shift ----------
def on_lightness(img, fn):
    """Apply fn to the L channel of the LAB colour space and keep the colour channels A and B."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge([fn(l), a, b]), cv2.COLOR_LAB2BGR)


def gamma_correct(img, target=115):
    """Brighten so the mean lightness moves to about `target`; gamma is chosen per image."""
    def fn(l):
        mean = np.clip(l.mean() / 255, 0.02, 0.98)
        gamma = np.log(target / 255) / np.log(mean)
        return cv2.LUT(l, np.uint8((np.arange(256) / 255.0) ** gamma * 255))
    return on_lightness(img, fn)


CONTRAST = {
    "Histogram equalisation": lambda im: on_lightness(im, cv2.equalizeHist),
    "CLAHE": lambda im: on_lightness(im, cv2.createCLAHE(2.0, (8, 8)).apply),
    "Gamma correction": gamma_correct,
}


# ---------- Edges (grey in, 0/255 edge map out) ----------
def _strongest(response, keep=0.10):
    """Keep the strongest 10% of pixels, so that methods are compared at the same edge density."""
    return np.uint8(response >= max(np.quantile(response, 1 - keep), 1e-6)) * 255


def sobel(grey):
    return _strongest(np.hypot(cv2.Sobel(grey, cv2.CV_64F, 1, 0), cv2.Sobel(grey, cv2.CV_64F, 0, 1)))


def laplacian(grey):
    return _strongest(np.abs(cv2.Laplacian(grey, cv2.CV_64F, ksize=3)))


def canny(grey):
    """Canny with thresholds set from the median brightness, so they adapt to each image."""
    m = np.median(grey)
    return cv2.Canny(grey, int(max(0, 0.67 * m)), int(min(255, 1.33 * m)))


EDGES = {"Sobel": sobel, "Laplacian": laplacian, "Canny": canny}


# ---------- Thresholding, morphology and watershed ----------
def otsu(grey):
    return cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def clean_mask(mask, size=5):
    """Opening removes small specks; closing then fills small holes."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def watershed(img, mask):
    """Split touching regions. Returns the image with region borders in red, and the region count."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    sure_fg = np.uint8(dist > 0.35 * dist.max()) * 255
    sure_bg = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=3)
    n, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[cv2.subtract(sure_bg, sure_fg) == 255] = 0  # 0 means "decide here"
    markers = cv2.watershed(img, markers)
    out = img.copy()
    out[cv2.dilate(np.uint8(markers == -1), np.ones((3, 3), np.uint8)) == 1] = (0, 0, 255)
    return out, n - 1


# ---------- The step chosen from the D3 experiments ----------
def preprocess(img):
    """Pipeline stage 2: correct brightness, then remove noise while keeping edges."""
    return FILTERS["Bilateral"](gamma_correct(img))
