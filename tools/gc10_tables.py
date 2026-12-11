"""Generate the cross-dataset comparison table (table5): four baseline protocols on NEU-DET vs GC10-DET.

Depends on results/tables/*.json (output of tools/evaluate.py).
Run: python tools/gc10_tables.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "results" / "paper" / "tables"

DATASETS = {
    "NEU-DET": {
        "S": ["baseline_scratch_seed42", "baseline_scratch_seed0", "baseline_scratch_seed1",
              "baseline_scratch_seed2", "baseline_scratch_seed3"],
        "M": ["baseline_pretmatched_seed42", "baseline_pretmatched_seed0", "baseline_pretmatched_seed1",
              "baseline_pretmatched_seed2", "baseline_pretmatched_seed3"],
        "W": ["baseline_yolo11n_unified", "baseline_yolo11n_seed0", "baseline_yolo11n_seed1",
              "baseline_yolo11n_seed2", "baseline_yolo11n_seed3"],
        "E": ["baseline_yolo11n_ema", "baseline_yolo11n_ema_seed0", "baseline_yolo11n_ema_seed1",
              "baseline_yolo11n_ema_seed2", "baseline_yolo11n_ema_seed3"],
    },
    "GC10-DET": {
        "S": [f"gc10_scratch_seed{s}" for s in (42, 0, 1)],
        "M": [f"gc10_pretmatched_seed{s}" for s in (42, 0, 1)],
        "W": [f"gc10_stock_seed{s}" for s in (42, 0, 1)],
        "E": [f"gc10_ema_seed{s}" for s in (42, 0, 1)],
    },
}
LABELS = {"S": "S scratch (64-ch)", "M": "M matched-width pretrained (64-ch)",
          "W": "W stock COCO-pretrained (80-ch)", "E": "EMA on scratch (64-ch)"}
METRICS = ["mAP50", "mAP50-95"]


def betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 200, 3e-7, 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < EPS:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1 - bt * betacf(b, a, 1 - x) / b


def paired(x: list[float], y: list[float]) -> tuple[float, float]:
    """mean difference x−y, two-tailed paired t-test p."""
    d = [a - b for a, b in zip(x, y)]
    n = len(d)
    sd = st.stdev(d)
    if sd == 0:
        return st.mean(d), 1.0
    t = st.mean(d) / (sd / math.sqrt(n))
    df = n - 1
    return st.mean(d), betai(df / 2, 0.5, df / (df + t * t))


def main() -> None:
    data: dict[str, dict[str, dict[str, list[float]]]] = {}
    for dataset, groups in DATASETS.items():
        data[dataset] = {}
        for key, tags in groups.items():
            runs = [json.loads((TABLES / f"{tag}.json").read_text(encoding="utf-8")) for tag in tags]
            data[dataset][key] = {m: [float(run[m]) for run in runs] for m in METRICS}

    lines: list[str] = []
    csv_rows: list[list] = []
    for metric in METRICS:
        lines += [f"### {metric}", "",
                  f"| Dataset | n | {LABELS['S']} | {LABELS['M']} | {LABELS['W']} | {LABELS['E']} | E−S | E−W |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for dataset in DATASETS:
            groups = data[dataset]
            n = len(groups["S"][metric])
            cells = [dataset, str(n)]
            for key in ("S", "M", "W", "E"):
                values = groups[key][metric]
                mean, std = st.mean(values), st.stdev(values)
                cells.append(f"{mean:.3f}±{std:.3f}")
                csv_rows.append([dataset, metric, key, round(mean, 4), round(std, 4), n])
            d_es, p_es = paired(groups["E"][metric], groups["S"][metric])
            d_ew, p_ew = paired(groups["E"][metric], groups["W"][metric])
            cells.append(f"{d_es * 100:+.2f} pp ({p_es:.3f})")
            cells.append(f"{d_ew * 100:+.2f} pp ({p_ew:.3f})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "*All models share the same protocol (300 epochs, AdamW, 640 px, batch 64) and the same "
        "seeds per dataset (5 for NEU-DET, 3 for GC10-DET). E−S is the gain against the scratch "
        "baseline, E−W the gain that the conventional protocol (stock COCO-pretrained baseline) "
        "would report; parentheses give the paired t-test p-value. The sign of E−W flips between "
        "datasets because the stock baseline is 1.8 pp worse than scratch on NEU-DET but 3.2 pp "
        "better on GC10-DET.*",
    ]
    (OUT / "table5_cross_dataset.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "table5_cross_dataset.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "metric", "method", "mean", "std", "n"])
        writer.writerows(csv_rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
