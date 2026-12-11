# mind-the-baseline

Official code and results for our paper (under review):
*Baseline construction confounds reported attention gains in YOLO11n for steel surface defect detection: a controlled multi-seed study*.

> This repository accompanies the manuscript above. It audits how the choice of baseline (COCO-pretrained versus from-scratch, and the resulting detection-head construction) affects the reported gains of attention modules, on NEU-DET and GC10-DET. Model weights and raw datasets are excluded due to size limits; see *Excluded assets*.
>
> Archived release: https://doi.org/10.5281/zenodo.25835341

## Overview

This study injects the **Efficient Multi-scale Attention (EMA)** module into the
high-resolution detection branches (P3–P5) of **YOLO11n** and evaluates it on
**NEU-DET** and **GC10-DET** under a *unified, fixed* training protocol with frozen
8:2 splits and multiple seeds (5 for NEU-DET, 3 for GC10-DET).

Key findings:

- Against a scratch baseline (mAP50 0.785±0.009, mAP50-95 0.460±0.006), EMA reaches
  0.791±0.008 and 0.465±0.005: +0.6 pp and +0.45 pp, positive on four of five seeds
  but **not statistically significant** (paired *t*-test, *p* = 0.34 and 0.19), at
  +38% batch-1 latency.
- A three-way baseline control shows that the apparent gain of attention modules is
  driven by **baseline construction**, with a metric-dependent decomposition: the stock
  COCO-pretrained baseline is 1.8 pp mAP50 and 1.05 pp mAP50-95 worse than scratch
  (*p* = 0.0028 and *p* = 0.0097). In mAP50, restoring the COCO detection head accounts
  for −1.5 pp (*p* = 0.010), while transferring backbone/neck weights alone changes
  mAP50 by only −0.3 pp (n.s.); in mAP50-95 the split is reversed (−0.75 pp, *p* = 0.056,
  for backbone/neck transfer vs. −0.30 pp, *p* = 0.021, for head restoration).
- The same EMA models appear to gain +2.3 pp under the conventional (COCO-pretrained)
  protocol, but on **GC10-DET the bias reverses sign**: the stock baseline is 3.2 pp
  mAP50 *better* than scratch (*p* = 0.0071), so EMA appears to lose 1.8 pp. Baseline
  construction thus shifts the reported mAP50 gain by 1.8–3.2 pp in either direction
  (≈1.0 pp in mAP50-95).
- An error decomposition shows EMA removes only 6 missed defects while adding 22 false
  positives at conf=0.25; CBAM and CAA are statistically indistinguishable from EMA, a
  P3+P4 placement matches P3–P5 at lower latency, and Wise-IoU yields no significant gain.

## Repository layout

```
mind-the-baseline/
├── configs/
│   ├── train_baseline.yaml          # unified training config (300 ep, bs 64, imgsz 640)
│   └── models/
│       ├── yolo11n-ema.yaml         # EMA at P3/P4/P5 (main model)
│       ├── yolo11n-ema-p34.yaml     # EMA-Light at P3/P4
│       ├── yolo11n-cbam.yaml        # CBAM ablation
│       └── yolo11n-caa.yaml         # CAA ablation
├── src/
│   ├── register.py                  # registers custom modules with ultralytics
│   └── modules/
│       ├── ema.py                   # Efficient Multi-scale Attention
│       ├── cbam.py / caa.py         # ablated attention modules
│       └── wiou.py                  # Wise-IoU regression loss (ablation)
├── tools/
│   ├── evaluate.py                  # unified eval: overall/per-class + Params/GFLOPs/FPS
│   ├── error_analysis.py            # error-type decomposition (TP/FN/FP_bg/FP_loc/FP_cls/FP_dup)
│   ├── verify_ap.py                 # independent AP recomputation (cross-checks ultralytics)
│   ├── bench_all.py / benchmark.py  # interleaved latency benchmarking
│   ├── attention_maps.py / gradcam.py
│   ├── paper_figures.py             # regenerates tables 1–4 and figures 1–4
│   ├── build_docx.py                # review version (A4, 1.5 spacing) from draft.md
│   ├── build_peerj_tex.py           # PeerJ Computer Science LaTeX from draft.md
│   └── build_ieee_docx.py           # IEEE Access template layout (needs official template)
├── splits/
│   ├── neu-det-8-2-seed42.json      # frozen split manifest (1440/360, sha256-verified)
│   └── gc10-det-8-2-seed42.json     # frozen split manifest (1845/461, sha256-verified)
├── results/
│   ├── tables/                      # per-seed .json/.csv/.md metrics
│   ├── analysis/                    # error-decomposition outputs
│   └── paper/
│       ├── draft.md                 # English manuscript source
│       ├── references.bib           # BibTeX references for the PeerJ LaTeX build
│       ├── manuscript_peerj.tex     # PeerJ Computer Science LaTeX source
│       ├── manuscript.docx          # review version (A4; gitignored)
│       └── manuscript_ieeeaccess.docx  # IEEE Access template layout (gitignored)
├── datasets/                        # raw datasets (gitignored; populate yourself)
├── neu-det.yml                      # NEU-DET config (6 classes)
├── gc10-det.yml                     # GC10-DET config (10 classes)
├── train.py                         # unified training entrypoint
└── requirements.txt
```

## Environment

- Python 3.12, PyTorch 2.3.0+cu121, CUDA 12.1
- Ultralytics **8.4.227** (pinned — custom modules are registered against this version)

```bash
pip install -r requirements.txt
```

## Data preparation

1. Download the NEU-DET dataset (1800 images, 6 defect classes).
2. Place images under `datasets/images/train` and `datasets/images/val`, labels
   under `datasets/labels/...`, following the layout expected by `neu-det.yml`.
3. The **exact 8:2 split** used in the paper is frozen in
   `splits/neu-det-8-2-seed42.json` (sha256 `17ab9ff2…`). Use
   `datasets/build_dataset.py` to materialize the split from the manifest so the
   train/val sets are byte-identical to the paper.

## Training

All variants share one protocol (`configs/train_baseline.yaml`): 300 epochs, batch 64,
imgsz 640, AdamW (lr0=1e-3), deterministic mode, mosaic with `close_mosaic=10`.

> **Note on initialization:** the primary models (scratch baseline, EMA, CBAM, CAA,
> EMA-Light, WIoU) are trained **from scratch** from their YAML configs under
> `configs/models/`; no pretrained weights are loaded. The matched-width pretrained (M)
> and stock COCO-pretrained (W) controls load pretrained weights as described in
> Section 4.7 of the manuscript and in the commands below.

```bash
# matched-width pretrained control (M): transfers backbone/neck tensors only
python train.py --model configs/models/yolo11n.yaml --data neu-det.yml \
  --init-weights models/yolo11n.pt --seed 42 --name baseline_pretmatched_seed42

# stock COCO-pretrained control (W): keeps the 80-channel classification branch
python train.py --model models/yolo11n.pt --data neu-det.yml \
  --seed 42 --name baseline_yolo11n_unified
```

```bash
# baseline
python train.py --model configs/models/yolo11n.yaml --data neu-det.yml --seed 42

# EMA (main model)
python train.py --model configs/models/yolo11n-ema.yaml --data neu-det.yml --seed 42

# EMA-Light (P3+P4 only)
python train.py --model configs/models/yolo11n-ema-p34.yaml --data neu-det.yml --seed 42

# Wise-IoU ablation
python train.py --model configs/models/yolo11n.yaml --data neu-det.yml --iou-loss WIoU --seed 42
```

Run across seeds `42, 0, 1, 2, 3` (Baseline/EMA/CBAM) or `42, 0, 1` (other ablations)
to reproduce the mean±std and paired *t*-tests in the paper.

## Evaluation

```bash
python tools/evaluate.py --weights runs/detect/<name>/weights/best.pt --data neu-det.yml
```

This writes overall and per-class metrics (mAP50 / mAP50-95 / P / R), parameter count,
GFLOPs, and single-image latency to `results/tables/`.

```bash
# error decomposition at conf=0.25, IoU=0.5
python tools/error_analysis.py --weights runs/detect/<name>/weights/best.pt

# regenerate tables 1–4 and figures 1–4 (Fig. 2 needs per-run training curves;
# Fig. 5 and Supplementary Fig. S1 are generated separately by tools/attention_maps.py)
python tools/paper_figures.py
python tools/attention_maps.py --weights runs/detect/<ema_run>/weights/best.pt

# build the PeerJ Computer Science LaTeX manuscript from draft.md
python tools/build_peerj_tex.py

# rebuild the Word manuscript from draft.md (review layout)
python tools/build_docx.py

# build the IEEE Access template layout (download the official template first)
python tools/build_ieee_docx.py --template /path/to/Access-Template-2024.docx
```

## Reproducibility notes

- `src/register.py` **must** be imported before loading any EMA/CBAM/CAA weights
  (done automatically by `train.py` and `tools/evaluate.py`).
- All reported numbers come from a single frozen split and protocol; no runs are
  mixed across configurations.
- Latency is measured with **interleaved** benchmarking across all weights to control
  for shared-GPU drift; absolute values vary between sessions, model *ranks* are stable.

## Excluded assets

Due to size limits, the following are **not** tracked in git:

- trained model weights (`*.pt`) — released as GitHub Release assets upon acceptance;
- the raw NEU-DET dataset (`datasets/images`, `datasets/labels`) — obtain from the
  official source and materialize with `splits/neu-det-8-2-seed42.json`;
- `results/paper/*.docx` — regenerate with `python tools/build_docx.py` (review layout)
  or `python tools/build_ieee_docx.py` (IEEE Access template layout).

## Citation

```bibtex
@article{mind_the_baseline,
  author  = {Liang, Ancai},
  title   = {Baseline construction confounds reported attention gains in YOLO11n for steel surface defect detection: a controlled multi-seed study},
  journal = {under review},
  year    = {2026},
}
```

The source code and evaluation scripts for this work are publicly available at
https://github.com/ancai/mind-the-baseline and archived at
https://doi.org/10.5281/zenodo.25835341.
