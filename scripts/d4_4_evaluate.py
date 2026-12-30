"""D4 step 4: compare the estimated distance and direction with the tape measurements.

Usage: python scripts/d4_4_evaluate.py
Writes results/d4_distance.csv and docs/figures/d4/distance.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import geometry as geo  # noqa: E402


def main(root=ROOT):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    camera, floor = (geo.load_json(root / "results" / f"{n}.json") for n in ("camera", "floor"))
    rows = [r for r in csv.DictReader(open(root / "data" / "distance" / "measurements.csv", newline="")) if r.get("u")]
    if not rows:
        raise SystemExit("No marked points yet. Run scripts/d4_3_mark.py first.")
    results = []
    print(f"{'file':14}{'object':12}{'true':>6}{'found':>7}{'error':>7}   direction (true / found)")
    for r in rows:
        found = geo.locate(float(r["u"]), float(r["v"]), camera, floor)
        true = float(r["true_distance_m"])
        if found is None:
            print(f"{r['file']:14}{r['object']:12}{true:6.2f}   above the horizon, no distance")
            continue
        err = found["distance_m"] - true
        results.append({"file": r["file"], "object": r["object"], "true_m": true, "found_m": round(found["distance_m"], 3),
                        "error_m": round(err, 3), "error_percent": round(100 * err / true, 1), "angle_deg": round(found["angle_deg"], 1),
                        "true_direction": r["true_direction"], "found_direction": found["direction"]})
        print(f"{r['file']:14}{r['object']:12}{true:6.2f}{found['distance_m']:7.2f}{err:+7.2f}   {r['true_direction']} / {found['direction']}")

    true, got = (np.array([r[k] for r in results]) for k in ("true_m", "found_m"))
    mae, pct = np.abs(got - true).mean(), 100 * (np.abs(got - true) / true).mean()
    right = np.mean([r["true_direction"] == r["found_direction"] for r in results])
    print(f"\nPoints: {len(results)}   mean error: {mae:.3f} m ({pct:.1f}%)   largest: {np.abs(got - true).max():.3f} m   direction correct: {right:.0%}")
    with open(root / "results" / "d4_distance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, results[0].keys())
        w.writeheader()
        w.writerows(results)

    top = max(true.max(), got.max()) * 1.1
    line = np.linspace(0.5, top, 100)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.fill_between(line, geo.distance_error_from_tilt(line, floor["height"], -1), geo.distance_error_from_tilt(line, floor["height"], 1),
                    color="#2A8C82", alpha=0.18, label="Effect of a 1° tilt error")
    ax.plot(line, line, color="#8A94A6", lw=1.5, label="Perfect")
    ax.plot(true, got, "o", color="#1B2A4A", label="Measured")
    ax.set(xlabel="Tape distance (m)", ylabel="Estimated distance (m)", xlim=(0, top), ylim=(0, top * 1.1))
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = root / "docs" / "figures" / "d4"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "distance.png", dpi=170)
    plt.close(fig)
    return {"mean_m": mae, "percent": pct, "max_m": np.abs(got - true).max(), "direction": right, "n": len(results)}


if __name__ == "__main__":
    main()
