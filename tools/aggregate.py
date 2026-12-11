"""Aggregate evaluate results across seeds into mean±std and compare between groups.

Usage:
    python tools/aggregate.py --group baseline baseline_yolo11n_unified baseline_yolo11n_seed0 baseline_yolo11n_seed1 \\
        --group ema baseline_yolo11n_ema baseline_yolo11n_ema_seed0 baseline_yolo11n_ema_seed1 \\
        --out seeds_compare
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

FIELDS = ["precision", "recall", "mAP50", "mAP50-95", "params_m", "gflops", "latency_ms", "fps"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate multiple evaluation groups and compare them")
    parser.add_argument("--group", action="append", nargs="+", metavar=("name", "tag..."), required=True)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load(tables: Path, tag: str) -> dict:
    data = json.loads((tables / f"{tag}.json").read_text(encoding="utf-8"))
    data["tag"] = tag
    return data


def fmt(values: list[float], digits: int = 3) -> str:
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.mean(values):.{digits}f}±{statistics.stdev(values):.{digits}f}"


def main() -> None:
    args = parse_args()
    tables = Path(args.tables)
    groups: dict[str, list[dict]] = {}
    for spec in args.group:
        name, tags = spec[0], spec[1:]
        groups[name] = [load(tables, t) for t in tags]

    summary: dict = {}
    # Overall metrics
    overall: dict[str, dict[str, list[float]]] = {g: {f: [] for f in FIELDS} for g in groups}
    for name, runs in groups.items():
        for run in runs:
            for f in FIELDS:
                if f in run:
                    overall[name][f].append(run[f])
        summary[name] = {f: {"mean": statistics.mean(overall[name][f]) if overall[name][f] else None,
                              "std": statistics.stdev(overall[name][f]) if len(overall[name][f]) > 1 else 0.0,
                              "values": overall[name][f]} for f in FIELDS}

    # Per class
    class_names: dict[int, str] = {}
    per_class: dict[str, dict[int, dict[str, list[float]]]] = {}
    for name, runs in groups.items():
        per_class[name] = {}
        for run in runs:
            for row in run.get("per_class", []):
                cid = row["class_id"]
                class_names[cid] = row["class"]
                per_class[name].setdefault(cid, {"mAP50": [], "mAP50-95": []})
                per_class[name][cid]["mAP50"].append(row["mAP50"])
                per_class[name][cid]["mAP50-95"].append(row["mAP50-95"])
        for cid in per_class[name]:
            per_class[name][cid] = {
                k: {"mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0, "values": v}
                for k, v in per_class[name][cid].items()
            }

    out_dir = tables
    (out_dir / f"{args.out}.json").write_text(
        json.dumps({"groups": {n: [r["tag"] for r in runs] for n, runs in groups.items()},
                    "overall": summary, "per_class": {n: {str(k): v for k, v in pc.items()} for n, pc in per_class.items()},
                    "class_names": {str(k): v for k, v in class_names.items()}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Tables
    lines = [f"### {args.out}", ""]
    group_names = list(groups)
    header = "| Metric | " + " | ".join(f"{n} (n={len(groups[n])})" for n in group_names) + " |"
    sep = "|" + "---|" * (len(group_names) + 1)
    lines += [header, sep]
    for f in FIELDS:
        row = f"| {f} | " + " | ".join(fmt(summary[n][f]["values"], 3 if f != "fps" else 1) for n in group_names) + " |"
        lines.append(row)
    lines.append("")
    lines.append("| Class (mAP50) | " + " | ".join(group_names) + " |")
    lines.append(sep)
    for cid in sorted(class_names):
        row = [class_names[cid]]
        for n in group_names:
            row.append(fmt(per_class[n][cid]["mAP50"]["values"]))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("| Class (mAP50-95) | " + " | ".join(group_names) + " |")
    lines.append(sep)
    for cid in sorted(class_names):
        row = [class_names[cid]]
        for n in group_names:
            row.append(fmt(per_class[n][cid]["mAP50-95"]["values"]))
        lines.append("| " + " | ".join(row) + " |")
    (out_dir / f"{args.out}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[saved] {out_dir / args.out}.json | .md")


if __name__ == "__main__":
    main()
