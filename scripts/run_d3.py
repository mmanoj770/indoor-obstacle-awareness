"""Run every D3 experiment on the sample photos.

Usage: python scripts/run_d3.py
Writes figures to docs/figures/d3/ and the measured averages to results/d3_metrics.csv

The sample photos are treated as the clean reference. We damage a copy in a known way (noise,
low light, rotation), apply each method, and measure how close the result is to the reference.
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as ft  # noqa: E402
from src import preprocessing as pp  # noqa: E402

FIG = ROOT / "docs" / "figures" / "d3"
ROOM, KITCHEN = "3030fcc2b2c9e66c", "2ebea253f54ba55f"  # samples A and E in D2
results = defaultdict(list)  # (experiment, method, measure) -> one value per photo


def grey(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def ssim(a, b):
    return structural_similarity(a, b, channel_axis=2 if a.ndim == 3 else None)


def log(experiment, method, **measures):
    for name, value in measures.items():
        results[experiment, method, name].append(float(value))


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - start) * 1000


def load():
    photos = {}
    for path in sorted((ROOT / "data" / "samples").glob("*.jpg")):
        img = cv2.imread(str(path))
        s = 640 / max(img.shape[:2])
        photos[path.stem] = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return photos


def panel(name, items, cols):
    """Save a grid of titled images."""
    rows = -(-len(items) // cols)
    h, w = items[0][1].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, (3.6 * h / w + 0.34) * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (title, img) in zip(np.ravel(axes), items):
        ax.imshow(img if img.ndim == 2 else img[..., ::-1], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=12.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / f"{name}.jpg", dpi=150, pil_kwargs={"quality": 88})
    plt.close(fig)


def edge_f1(edges, reference, tol=1):
    """Agreement of two edge maps, allowing edges to be `tol` pixel apart."""
    k = np.ones((2 * tol + 1,) * 2, np.uint8)
    e, r = edges > 0, reference > 0
    precision = (e & (cv2.dilate(reference, k) > 0)).sum() / max(e.sum(), 1)
    recall = (r & (cv2.dilate(edges, k) > 0)).sum() / max(r.sum(), 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def filtering(photos):
    for key, img in photos.items():
        for label, noisy in (("Gaussian noise", pp.add_gaussian_noise(img)),
                             ("Salt-and-pepper noise", pp.add_salt_pepper(img))):
            log(label, "No filter", psnr=psnr(img, noisy), ssim=ssim(img, noisy))
            shown = [("Original", img), (label, noisy)]
            for name, fn in pp.FILTERS.items():
                out, ms = timed(fn, noisy)
                log(label, name, psnr=psnr(img, out), ssim=ssim(img, out), ms=ms)
                shown.append((name, out))
            if key == ROOM:
                y, x = 150, 180  # zoom on the chairs, where the differences are visible
                panel("filter_" + label.split()[0].lower(), [(t, i[y:y + 220, x:x + 300]) for t, i in shown], 3)


def contrast(photos):
    for key, img in photos.items():
        dim = pp.make_dim(img)
        log("Low light", "No correction", psnr=psnr(img, dim), ssim=ssim(img, dim))
        shown = [("Original", img), ("Simulated low light", dim)]
        for name, fn in pp.CONTRAST.items():
            out, ms = timed(fn, dim)
            log("Low light", name, psnr=psnr(img, out), ssim=ssim(img, out), ms=ms)
            shown.append((name, out))
        if key == ROOM:
            hsv, lab = cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            panel("contrast", shown + [("Gamma, then bilateral filter", pp.preprocess(dim))], 3)
            panel("colour", [("RGB", img), ("Grey", grey(img)), ("HSV: hue", np.uint8(hsv[..., 0] * (255 / 179))),
                             ("HSV: saturation", hsv[..., 1]), ("LAB: lightness", lab[..., 0]), ("LAB: B (blue to yellow)", lab[..., 2])], 3)


def edges(photos):
    for key, img in photos.items():
        noisy = pp.add_gaussian_noise(img)
        smooth = pp.FILTERS["Bilateral"](noisy)
        shown = []
        for name, fn in pp.EDGES.items():
            clean = fn(grey(img))
            log("Edges", name, f1_noisy=edge_f1(fn(grey(noisy)), clean), f1_filtered=edge_f1(fn(grey(smooth)), clean))
            shown.append((name + ", clean photo", clean))
        for name, fn in pp.EDGES.items():
            shown.append((name + ", noisy photo", fn(grey(noisy))))
        for name, fn in pp.EDGES.items():
            shown.append((name + ", noisy then filtered", fn(grey(smooth))))
        if key == ROOM:
            panel("edges", shown, 3)


def segmentation(photos):
    for key, img in photos.items():
        raw = pp.otsu(grey(pp.FILTERS["Gaussian"](img)))
        clean = pp.clean_mask(raw)
        count = lambda m: cv2.connectedComponents(m)[0] - 1  # noqa: E731
        log("Regions", "Otsu threshold", count=count(raw))
        log("Regions", "After morphology", count=count(clean))
        split, n = pp.watershed(img, clean)
        log("Regions", "Watershed", count=n)
        if key == KITCHEN:
            panel("segmentation", [("Original", img), ("Otsu threshold", raw), ("After opening and closing", clean), ("Watershed borders", split)], 2)


def corners_and_features(photos):
    for key, img in photos.items():
        view, H = ft.second_view(img)
        views = {"Rotated and scaled": view, "Also dim and noisy": pp.add_gaussian_noise(pp.make_dim(view), 8)}
        for kind in ("SIFT", "ORB"):
            for label, second in views.items():
                (k1, d1), ms = timed(ft.detect, grey(img), kind)
                k2, d2 = ft.detect(grey(second), kind)
                found = ft.match(d1, d2, kind)
                ok = ft.correct_matches(k1, k2, found, H)
                log("Matching: " + label, kind, correct=ok.sum(), precision=ok.mean() if len(ok) else 0, ms=ms)
                if key == ROOM and label == "Also dim and noisy":
                    good = [m for m, o in zip(found, ok) if o][::max(1, ok.sum() // 40)]
                    pic = cv2.drawMatches(img, k1, second, k2, good, None, matchColor=(0, 220, 0), singlePointColor=(0, 0, 0), flags=2)
                    cv2.imwrite(str(FIG / f"match_{kind.lower()}.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if key == ROOM:
            shown = []
            for name, fn in (("Harris corners", ft.harris), ("Shi-Tomasi corners", ft.shi_tomasi)):
                pic = img.copy()
                for x, y in np.int32(fn(grey(img))).reshape(-1, 2):
                    cv2.circle(pic, (int(x), int(y)), 4, (0, 0, 255), -1)
                shown.append((name, pic))
            for kind in ("SIFT", "ORB"):
                k = sorted(ft.detect(grey(img), kind)[0], key=lambda p: -p.response)[:150]
                pic = img.copy()
                for p in k:
                    cv2.circle(pic, (int(p.pt[0]), int(p.pt[1])), 4, (0, 0, 255), -1)
                shown.append((kind + ", strongest 150", pic))
            panel("corners", shown, 2)


def pca(photos):
    data = {k: ft.detect(grey(i), "SIFT") for k, i in photos.items()}
    curves = []
    for key, img in photos.items():
        # Fit on the other five photos, so the test photo is never seen
        model = ft.PCA().fit(np.vstack([d for k, (_, d) in data.items() if k != key]))
        curves.append(np.cumsum(model.ratio))
        view, H = ft.second_view(img)
        k1, d1 = data[key]
        k2, d2 = ft.detect(grey(view), "SIFT")
        for k in (8, 16, 32, 64, 128):
            a, b = model.transform(d1, k), model.transform(d2, k)
            found, ms = timed(ft.match, a, b, "SIFT")
            ok = ft.correct_matches(k1, k2, found, H)
            log("PCA on SIFT", f"{k} values", variance=curves[-1][k - 1], correct=ok.sum(), precision=ok.mean(), ms=ms)
    fig, ax = plt.subplots(figsize=(6.4, 3))
    curve = np.mean(curves, 0) * 100
    ax.plot(range(1, 129), curve, color="#1B2A4A", lw=2.2)
    for k in (16, 32, 64):
        ax.plot(k, curve[k - 1], "o", color="#C0392B")
        ax.annotate(f"{k} values: {curve[k - 1]:.0f}%", (k, curve[k - 1]), (6, -15), textcoords="offset points", fontsize=11)
    ax.set(xlabel="Values kept per SIFT descriptor (out of 128)", ylabel="Variance kept (%)", xlim=(0, 128), ylim=(0, 103))
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "pca.png", dpi=170)
    plt.close(fig)


def before_after(photos):
    """The chosen pipeline step on every photo, damaged by low light and noise together."""
    shown = []
    for key, img in photos.items():
        bad = pp.add_gaussian_noise(pp.make_dim(img), 8)
        out, ms = timed(pp.preprocess, bad)
        log("Chosen pipeline", "Before", psnr=psnr(img, bad), ssim=ssim(img, bad))
        log("Chosen pipeline", "After", psnr=psnr(img, out), ssim=ssim(img, out), ms=ms)
        # the alternative order and filters, to check the choice
        for name, fn in pp.FILTERS.items():
            for order, res in (("filter first", pp.gamma_correct(fn(bad))), ("gamma first", fn(pp.gamma_correct(bad)))):
                log("Pipeline options", f"{name}, {order}", psnr=psnr(img, res), ssim=ssim(img, res))
        if key in (ROOM, KITCHEN):
            shown += [("Reference photo", img), ("Before: dim and noisy", bad), ("After preprocessing", out)]
    panel("before_after", shown, 3)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    photos = load()
    cv2.setNumThreads(1)  # steadier timings
    for fn in (*pp.FILTERS.values(), *pp.CONTRAST.values()):  # warm up, so first timings are fair
        fn(photos[ROOM])
    for kind in ("SIFT", "ORB"):
        ft.detect(grey(photos[ROOM]), kind)
    for experiment in (filtering, contrast, edges, segmentation, corners_and_features, pca, before_after):
        experiment(photos)
    out = ROOT / "results" / "d3_metrics.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "method", "measure", "mean", "min", "max", "photos"])
        for (e, m, name), v in results.items():
            w.writerow([e, m, name, round(np.mean(v), 3), round(min(v), 3), round(max(v), 3), len(v)])
            print(f"{e:32}{m:32}{name:12}{np.mean(v):9.3f}")


if __name__ == "__main__":
    main()
