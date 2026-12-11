"""EMA attention-weight visualization (replacing Grad-CAM).

Extracts the two weight tensors that actually modulate features in EMA's forward pass,
without gradients or cross-layer comparability issues:
    1. Coordinate gate: coord = sigmoid(x_h) * sigmoid(x_w) (H/W pooling + 1x1 convolution);
    2. Cross-spatial weights: weights = sigmoid(x11@x12 + x21@x22) (two softmax cross-attention branches).

Usage (on the GPU host):
    python tools/attention_maps.py --weights runs/detect/baseline_yolo11n_ema/weights/best.pt

Output:
    results/analysis/attention/<case>_<cls>_<stem>.png        single-case three-panel image
    results/paper/figures/fig5_attention_maps.png             main figure (two representative cases, 600 dpi)
    results/paper/figures/figS1_attention_maps_remaining.png  supplementary figure (remaining cases, 600 dpi)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import src.register  # noqa: F401
from ultralytics import YOLO

from gradcam import CLASS_NAMES, draw_gt, letterbox  # noqa: E402

SAMPLES = [
    {"stem": "crazing_111", "class": "crazing", "case": "improved"},
    {"stem": "pitted_surface_216", "class": "pitted_surface", "case": "improved"},
    {"stem": "rolled-in_scale_193", "class": "rolled-in_scale", "case": "improved"},
    {"stem": "crazing_119", "class": "crazing", "case": "unresolved"},
]

# Main figure: two representative cases (one improved, one unresolved).
MAIN_STEMS = {"crazing_111", "crazing_119"}
SUPPLEMENTARY_STEMS = {"pitted_surface_216", "rolled-in_scale_193"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EMA attention-weight maps")
    parser.add_argument("--weights", default="runs/detect/baseline_yolo11n_ema/weights/best.pt")
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", default="results/analysis/attention")
    parser.add_argument("--fig", default="results/paper/figures/fig5_attention_maps.png")
    parser.add_argument(
        "--fig-supp",
        default="results/paper/figures/figS1_attention_maps_remaining.png",
    )
    return parser.parse_args()


@torch.no_grad()
def ema_attention_maps(module: torch.nn.Module, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce intermediate quantities of EMA.forward and return (coord map, weight map), each [h, w]."""
    b, c, h, w = x.size()
    groups = module.groups
    group_x = x.reshape(b * groups, -1, h, w)

    x_h = module.pool_h(group_x)
    x_w = module.pool_w(group_x).permute(0, 1, 3, 2)
    hw = module.conv1x1(torch.cat([x_h, x_w], dim=2))
    x_h, x_w = torch.split(hw, [h, w], dim=2)
    coord = x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid()  # [b*g, c/g, h, w]

    x1 = module.gn(group_x * coord)
    x2 = module.conv3x3(group_x)
    x11 = module.softmax(module.agp(x1).reshape(b * groups, -1, 1).permute(0, 2, 1))
    x12 = x2.reshape(b * groups, c // groups, -1)
    x21 = module.softmax(module.agp(x2).reshape(b * groups, -1, 1).permute(0, 2, 1))
    x22 = x1.reshape(b * groups, c // groups, -1)
    weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * groups, 1, h, w).sigmoid()

    coord_map = coord.mean(dim=(0, 1)).float().cpu().numpy()
    weight_map = weights.mean(dim=0)[0].float().cpu().numpy()
    return coord_map, weight_map


def unletterbox(cam: np.ndarray, meta: dict, size: int) -> np.ndarray:
    cam = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR)
    cam = cam[meta["top"]:meta["top"] + meta["nh"], meta["left"]:meta["left"] + meta["nw"]]
    return cv2.resize(cam, (meta["w"], meta["h"]), interpolation=cv2.INTER_LINEAR)


def overlay_rgb(img_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    # Sigmoid weights concentrate near 0.5, so direct [0, 1] coloring looks nearly uniform;
    # stretch contrast to the 2nd-98th percentile to reveal spatial modulation (visualization only).
    lo, hi = np.percentile(cam, [2, 98])
    stretched = np.clip((cam - lo) / (hi - lo + 1e-8), 0, 1)
    heat = cv2.applyColorMap(np.uint8(255 * stretched), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(img_bgr, 1 - alpha, heat, alpha, 0)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def main() -> None:
    args = parse_args()
    device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    net = model.model.eval().to(device)
    detect = net.model[-1]
    target = net.model[detect.f[0]]  # EMA module on the P3 branch
    assert target.__class__.__name__ == "EMA", f"Target layer is not EMA: {target.__class__.__name__}"

    captured = {}

    def hook(_module, inputs, _output):
        captured["input"] = inputs[0].detach()

    handle = target.register_forward_hook(hook)

    img_dir = Path(args.data_root) / "images/val"
    label_dir = Path(args.data_root) / "labels/val"
    rows = []
    for sample in SAMPLES:
        stem, cls, case = sample["stem"], sample["class"], sample["case"]
        cls_id = CLASS_NAMES.index(cls)
        img = cv2.imread(str(next(img_dir.glob(f"{stem}.*"))))
        canvas, meta = letterbox(img, args.imgsz)
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0)[None].to(device)
        with torch.no_grad():
            net(tensor)
        coord, weights = ema_attention_maps(target, captured["input"])
        coord = unletterbox(coord, meta, args.imgsz)
        weights = unletterbox(weights, meta, args.imgsz)

        gt_rgb = cv2.cvtColor(draw_gt(img, label_dir / f"{stem}.txt", cls_id), cv2.COLOR_BGR2RGB)
        panels = [gt_rgb, overlay_rgb(img, coord), overlay_rgb(img, weights)]
        titles = [f"GT ({cls})", "EMA coord gate", "EMA cross-spatial weights"]

        height = 320
        resized = [cv2.resize(cv2.cvtColor(p, cv2.COLOR_RGB2BGR),
                              (int(p.shape[1] * height / p.shape[0]), height)) for p in panels]
        gap = np.full((height, 6, 3), 255, dtype=np.uint8)
        row = []
        for panel, title in zip(resized, titles):
            cv2.putText(panel, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            row += [panel, gap]
        sheet = np.concatenate(row[:-1], axis=1)
        out_path = out_dir / f"{case}_{cls}_{stem}.png"
        cv2.imwrite(str(out_path), sheet)
        print(f"[saved] {out_path}", flush=True)
        rows.append({"sample": sample, "panels": panels, "coord": coord, "weights": weights,
                     "gt": gt_rgb})
    handle.remove()

    def save_composite(subset: list[dict], out_path: str) -> None:
        fig, axes = plt.subplots(len(subset), 3, figsize=(7.0, 2.05 * len(subset)))
        axes = np.atleast_2d(axes)
        col_titles = ["Image + GT", "EMA coordinate gate (P3)*", "EMA cross-spatial weights (P3)*"]
        for r, item in enumerate(subset):
            for c in range(3):
                ax = axes[r, c]
                ax.imshow(item["panels"][c])
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(col_titles[c], fontsize=8.5)
                if c == 0:
                    ax.set_ylabel(
                        f"{item['sample']['stem']}\n({item['sample']['case']})",
                        fontsize=8,
                    )
        fig.tight_layout(rect=(0, 0.025, 1, 1))
        fig.text(
            0.5,
            0.005,
            "*Attention maps are contrast-stretched (2nd-98th percentile) for visualization.",
            ha="center",
            fontsize=7,
        )
        fig.savefig(out_path, dpi=600, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved] {out_path}", flush=True)

    save_composite([r for r in rows if r["sample"]["stem"] in MAIN_STEMS], args.fig)
    supp = [r for r in rows if r["sample"]["stem"] in SUPPLEMENTARY_STEMS]
    if supp:
        save_composite(supp, args.fig_supp)


if __name__ == "__main__":
    main()
