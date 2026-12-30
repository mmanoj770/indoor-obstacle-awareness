"""D4 step 0: make the printable checkerboard (A4 landscape, 10 x 7 squares of exactly 25 mm).

Usage: python scripts/d4_0_make_board.py   -> D4/checkerboard_A4.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "D4" / "checkerboard_A4.pdf"
PAGE_W, PAGE_H, SQ = 297, 210, 25  # millimetres

fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, PAGE_W), ylim=(0, PAGE_H))
ax.axis("off")
x0, y0 = (PAGE_W - 10 * SQ) / 2, (PAGE_H - 7 * SQ) / 2 + 3
for r in range(7):
    for c in range(10):
        if (r + c) % 2 == 0:
            ax.add_patch(Rectangle((x0 + c * SQ, y0 + r * SQ), SQ, SQ, color="black", lw=0))
ax.text(PAGE_W / 2, 8, "Print at 100% (Actual size). Each square must measure 25 mm: 4 squares = 100 mm.",
        ha="center", fontsize=9, color="#555555")
fig.savefig(OUT)
print("saved", OUT)
