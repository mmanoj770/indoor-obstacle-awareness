# Indoor Obstacle Awareness System for Visually Impaired Users

A computer vision system that detects indoor objects, estimates their direction and distance, prioritises obstacles and announces them through speech. It is an affordable aid used **alongside** a white cane, not a replacement for it.

Mini project for 24ADI009 Computer Vision, Team 17: Manoj M, Pranesh M, Siddharth P.

![Pipeline](docs/figures/pipeline.png)

## Status

| Deliverable | Content | State |
|---|---|---|
| D1 | [Team details and problem statement](D1/Team17_D1_IndoorObstacleAwareness.pdf) | Done |
| D2 | [Literature, dataset and pipeline](D2/Team17_D2_IndoorObstacleAwareness.pdf) | Done |
| D3 | [Preprocessing and features](D3/Team17_D3_IndoorObstacleAwareness.pdf) | Done |
| R1 | [Mid Review I slides](R1/Team17_R1_IndoorObstacleAwareness.pptx) | Ready |
| D4 | Camera calibration and distance | Not started |
| D5 | Object detector and metrics | Not started |
| D6, D7 | Transformer comparison, full demo and report | Not started |

## Setup

Needs Python 3.10 or later.

```bash
git clone https://github.com/mmanoj770/indoor-obstacle-awareness.git
cd indoor-obstacle-awareness
pip install -r requirements.txt
```

## How to run

```bash
python scripts/draw_samples.py    # draws the labelled boxes on the sample photos
python scripts/count_classes.py   # counts our classes in the official label files
python scripts/run_d3.py          # runs every D3 experiment (about one minute)
```

## D3 results

Six sample photos were dimmed and made noisy, then restored. Averages over the six photos:

| | PSNR (dB) | SSIM |
|---|---|---|
| Before | 11.0 | 0.41 |
| After gamma correction and bilateral filter | 17.6 | 0.71 |

![Before and after](docs/figures/d3/before_after.jpg)

All measured values are in [results/d3_metrics.csv](results/d3_metrics.csv). The code is in `src/preprocessing.py` and `src/features.py`.

## Dataset

An indoor subset of [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) with 8 classes: Person, Chair, Table, Couch, Bed, Door, Stairs and Cabinet. Annotations are licensed by Google LLC under CC BY 4.0. Images are listed as CC BY 2.0.

`data/samples/` holds six photos, their boxes (`labels.csv`) and photographer credits (`credits.csv`). The full dataset is not stored here.

## References

Papers and dataset citations are listed in the [D2 document](D2/Team17_D2_IndoorObstacleAwareness.pdf).
