"""生成论文用对比表与图（Phase 3：n=5 主对比 + 模块/损失消融 + 误差分解）。

输入：
    results/tables/<run>.json              evaluate.py 输出（整体 + 逐类指标）
    results/tables/bench_<run>.json        benchmark.py 输出（受控延迟，可缺省回退 evaluate 值）
    runs/detect/<run>/results.csv          训练曲线原始记录
    results/analysis/fp_summary.json       误差分解（conf = 0.25）
    results/analysis/conf50/fp_summary.json 误差分解（conf = 0.5）

输出（默认 results/paper）：
    tables/table1_overall.md|.csv          整体指标（均值±标准差，含 n 与 Δbaseline）
    tables/table2_per_class.md|.csv        逐类 mAP50 / mAP50-95
    tables/table3_efficiency.md|.csv       参数量 / GFLOPs / 延迟 / FPS
    tables/table4_error_analysis.md|.csv   FP 分解（TP/FN/背景/定位/分类/重复）
    figures/fig1_per_class_map.png         逐类柱状图（baseline/EMA/CBAM，5 seeds）
    figures/fig2_training_curves.png       验证曲线均值±std 带（5 seeds）
    figures/fig3_accuracy_latency.png      精度-延迟权衡（六方案）
    figures/fig4_error_composition.png     误差组成（TP/FN + FP 堆叠分解）
    figures/fig5_attention_maps.png        由 tools/attention_maps.py 生成
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "runs" / "detect"
ANALYSIS = ROOT / "results" / "analysis"
OUT = ROOT / "results" / "paper"

GROUPS = [
    # 参考基线：从零训练（与所有注意力变体初始化口径一致）
    ("Baseline (scratch init)", "baseline",
     ["baseline_scratch_seed42", "baseline_scratch_seed0", "baseline_scratch_seed1",
      "baseline_scratch_seed2", "baseline_scratch_seed3"]),
    # 等宽预训练对照：只迁移 backbone/neck，保持 64 通道头，用于分离头宽与初始化
    ("Baseline (matched-width pretrained init)", "baseline_mw",
     ["baseline_pretmatched_seed42", "baseline_pretmatched_seed0", "baseline_pretmatched_seed1",
      "baseline_pretmatched_seed2", "baseline_pretmatched_seed3"]),
    ("EMA (P3-P5)", "ema",
     ["baseline_yolo11n_ema", "baseline_yolo11n_ema_seed0", "baseline_yolo11n_ema_seed1",
      "baseline_yolo11n_ema_seed2", "baseline_yolo11n_ema_seed3"]),
    ("CBAM (P3-P5)", "cbam",
     ["baseline_yolo11n_cbam_seed42", "baseline_yolo11n_cbam_seed0", "baseline_yolo11n_cbam_seed1",
      "baseline_yolo11n_cbam_seed2", "baseline_yolo11n_cbam_seed3"]),
    ("CAA (P3-P5)", "caa",
     ["baseline_yolo11n_caa_seed42", "baseline_yolo11n_caa_seed0", "baseline_yolo11n_caa_seed1"]),
    ("EMA-Light (P3-P4)", "light",
     ["baseline_yolo11n_ema_p34_seed42", "baseline_yolo11n_ema_p34_seed0", "baseline_yolo11n_ema_p34_seed1"]),
    ("Baseline + WIoU", "wiou",
     ["baseline_scratch_wiou_seed42", "baseline_scratch_wiou_seed0", "baseline_scratch_wiou_seed1"]),
    # 初始化对照：COCO 预训练基线（早期口径，仅用于消融初始化影响，不作为参考基线）
    ("Baseline (stock COCO-pretrained, 80-ch head)", "baseline_pt",
     ["baseline_yolo11n_unified", "baseline_yolo11n_seed0", "baseline_yolo11n_seed1",
      "baseline_yolo11n_seed2", "baseline_yolo11n_seed3"]),
]
CONTROL_KEYS = {"baseline_mw", "baseline_pt"}
ORDER = [key for _, key, _ in GROUPS if key not in CONTROL_KEYS]
ORDER_ALL = [key for _, key, _ in GROUPS]
MAIN = ["baseline", "ema", "cbam"]  # 5-seed 主对比，图 1/2 使用

COLORS = {"baseline": "#4C72B0", "ema": "#DD8452", "cbam": "#55A868",
          "caa": "#C44E52", "light": "#8172B3", "wiou": "#937860",
          "baseline_mw": "#B5B5B5", "baseline_pt": "#8C8C8C"}
# 结果标签与运行目录名不一致时的映射（seed 42 基线以 unified 标签存表）
RUN_DIR = {"baseline_yolo11n_unified": "baseline_yolo11n"}
METRICS = ["precision", "recall", "mAP50", "mAP50-95"]
CLASS_ORDER = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
FP_KEYS = ["fp_bg", "fp_loc", "fp_cls", "fp_dup"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt(mean: float, std: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def collect() -> dict:
    data = {}
    for label, key, tags in GROUPS:
        runs = [load_json(TABLES / f"{tag}.json") for tag in tags]
        entry = {"label": label, "tags": tags, "n": len(tags), "runs": runs}
        entry["overall"] = {metric: mean_std([float(run[metric]) for run in runs]) for metric in METRICS}
        entry["params"] = mean_std([float(run["params_m"]) for run in runs])
        entry["gflops"] = mean_std([float(run["gflops"]) for run in runs])

        latencies, fps_list = [], []
        for tag, run in zip(tags, runs):
            bench_path = TABLES / f"bench_{tag}.json"
            bench = load_json(bench_path) if bench_path.exists() else run
            latencies.append(float(bench["latency_ms"]))
            fps_list.append(float(bench["fps"]))
        entry["latency"] = mean_std(latencies)
        entry["fps"] = mean_std(fps_list)

        per_class: dict[str, dict[str, tuple[float, float]]] = {}
        for name in CLASS_ORDER:
            for metric in ["mAP50", "mAP50-95"]:
                values = []
                for run in runs:
                    match = [row for row in run["per_class"] if row["class"] == name]
                    values.append(float(match[0][metric]) if match else 0.0)
                per_class.setdefault(name, {})[metric] = mean_std(values)
        entry["per_class"] = per_class
        data[key] = entry
    return data


def write_overall(data: dict) -> None:
    base = data["baseline"]["overall"]
    lines = ["| Method | n | P | R | mAP50 | mAP50-95 |", "|---|---:|---:|---:|---:|---:|"]
    rows = []
    for key in ORDER_ALL:
        entry = data[key]
        cells = [entry["label"], str(entry["n"])]
        for metric in METRICS:
            mean, std = entry["overall"][metric]
            if key == "baseline":
                cells.append(fmt(mean, std))
            else:
                delta = mean - base[metric][0]
                cells.append(f"{mean:.3f}±{std:.3f} ({delta:+.3f})")
        lines.append("| " + " | ".join(cells) + " |")
        rows.append([entry["label"], entry["n"]]
                    + [round(entry["overall"][m][0], 4) for m in METRICS]
                    + [round(entry["overall"][m][1], 4) for m in METRICS])
    lines += ["", "*Values in parentheses are differences from the scratch-initialized baseline. "
                  "Baseline/EMA/CBAM use 5 seeds; the other rows use 3 seeds. The two pretrained "
                  "rows are baseline controls, not reference methods: the matched-width variant "
                  "transfers only backbone/neck weights into the same 64-channel graph.*"]
    (OUT / "tables" / "table1_overall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "tables" / "table1_overall.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "n"] + [f"{m}_mean" for m in METRICS] + [f"{m}_std" for m in METRICS])
        writer.writerows(rows)


def write_per_class(data: dict) -> None:
    header = "| Class | " + " | ".join(data[k]["label"] for k in ORDER) + " |"
    sep = "|---|" + "---:|" * len(ORDER)
    rows = []
    lines = []
    for metric in ["mAP50", "mAP50-95"]:
        lines += [f"### {metric}", "", header, sep]
        for name in CLASS_ORDER:
            cells = [name] + [fmt(*data[k]["per_class"][name][metric]) for k in ORDER]
            lines.append("| " + " | ".join(cells) + " |")
            for k in ORDER:
                mean, std = data[k]["per_class"][name][metric]
                rows.append([metric, name, data[k]["label"], round(mean, 4), round(std, 4)])
        lines.append("")
    (OUT / "tables" / "table2_per_class.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "tables" / "table2_per_class.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "class", "model", "mean", "std"])
        writer.writerows(rows)


def write_efficiency(data: dict) -> None:
    lines = ["| Method | Params (M) | GFLOPs | Latency (ms) | FPS |", "|---|---:|---:|---:|---:|"]
    rows = []
    for key in ORDER_ALL:
        entry = data[key]
        lines.append(
            f"| {entry['label']} | {entry['params'][0]:.3f} | {entry['gflops'][0]:.3f} | "
            f"{entry['latency'][0]:.2f}±{entry['latency'][1]:.2f} | {entry['fps'][0]:.1f} |"
        )
        rows.append([entry["label"], round(entry["params"][0], 3), round(entry["gflops"][0], 3),
                     round(entry["latency"][0], 3), round(entry["latency"][1], 3),
                     round(entry["fps"][0], 1)])
    lines += ["", "*Latency: batch = 1 forward only, all models benchmarked interleaved on the same GPU "
                  "state, median of 3×200 runs, mean±std over seeds. WIoU does not change the "
                  "network structure. The per-run `latency_ms` stored in the result JSONs comes from "
                  "the evaluation timer and differs from these benchmark values; use the `bench_*.json` files.*"]
    (OUT / "tables" / "table3_efficiency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "tables" / "table3_efficiency.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "params_m", "gflops", "latency_ms", "latency_std", "fps"])
        writer.writerows(rows)


def write_error_analysis(data: dict) -> None:
    fp = load_json(ANALYSIS / "fp_summary.json")
    tags = [t for t in ["baseline", "ema", "cbam"] if t in fp]
    labels = {t: data[t]["label"] for t in tags}

    lines = ["### Error decomposition (conf = 0.25, match IoU = 0.5; 360 validation images; "
             "seed-42 weights)", "",
             "| Model | TP | FN | FP_bg | FP_loc | FP_cls | FP_dup | FP_total |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for tag in tags:
        row = fp[tag]["overall"]
        lines.append(f"| {labels[tag]} | {row['tp']} | {row['fn']} | {row['fp_bg']} | "
                     f"{row['fp_loc']} | {row['fp_cls']} | {row['fp_dup']} | {row['fp_total']} |")
        rows.append(["overall", "all", labels[tag]] + [row[k] for k in ["tp", "fn", *FP_KEYS, "fp_total"]])

    lines += ["", "### Per class (conf = 0.25)", "",
              "| Class | Model | GT | TP | FN | FP_bg | FP_loc | FP_dup |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in CLASS_ORDER:
        for tag in tags:
            row = next(r for r in fp[tag]["per_class"] if r["class"] == name)
            lines.append(f"| {name} | {labels[tag]} | {row['gt']} | {row['tp']} | {row['fn']} | "
                         f"{row['fp_bg']} | {row['fp_loc']} | {row['fp_dup']} |")
            rows.append(["per_class", name, labels[tag], row["gt"], row["tp"], row["fn"],
                         row["fp_bg"], row["fp_loc"], row["fp_dup"]])

    conf50_path = ANALYSIS / "conf50" / "fp_summary.json"
    if conf50_path.exists():
        fp50 = load_json(conf50_path)
        lines += ["", "### High threshold check (conf = 0.5)", "",
                  "| Model | TP | FN | FP_bg | FP_loc | FP_total |", "|---|---:|---:|---:|---:|---:|"]
        for tag, row in fp50.items():
            if tag not in labels:
                continue
            overall = row["overall"]
            lines.append(f"| {labels[tag]} | {overall['tp']} | {overall['fn']} | {overall['fp_bg']} | "
                         f"{overall['fp_loc']} | {overall['fp_total']} |")

        # 置信度区间分解：解释“mAP 更高但高阈值 TP 更少”的曲线交叉现象
        lines += ["", "### Confidence band decomposition (conf = 0.25 to 0.5; seed-42 weights)", "",
                  "| Model | ΔTP in (0.25, 0.5) | ΔFP in (0.25, 0.5) | Band precision | TP ≥ 0.5 | FP ≥ 0.5 | Max recall @0.25 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for tag in [t for t in ["baseline", "ema"] if t in fp50 and t in fp]:
            lo, hi = fp[tag]["overall"], fp50[tag]["overall"]
            d_tp = lo["tp"] - hi["tp"]
            d_fp = lo["fp_total"] - hi["fp_total"]
            lines.append(f"| {labels[tag]} | {d_tp} | {d_fp} | {d_tp / max(d_tp + d_fp, 1):.3f} | "
                         f"{hi['tp']} | {hi['fp_total']} | {lo['tp'] / lo['gt']:.3f} |")
        lines += ["", "*EMA reaches a slightly higher maximum recall at conf = 0.25 (0.759 vs. 0.752) and "
                      "retains more true positives at conf ≥ 0.5 (518 vs. 491), but at the cost of more "
                      "false positives; its medium-band precision is not higher (0.317 vs. 0.337). The "
                      "net AP difference is small and comparable to run-to-run variability.*"]

    lines += ["", "*FP_bg: IoU < 0.1 with every GT; FP_loc: best same-class IoU in [0.1, 0.5); "
                  "FP_cls: IoU ≥ 0.5 with a wrong class; FP_dup: duplicate detections; "
                  "FN: unmatched ground truth.*", "",
              "*Inference settings: FP32, imgsz = 640, NMS IoU = 0.7, max_det = 300; all models are "
              "evaluated with the same pipeline, so comparisons between models are consistent.*"]
    (OUT / "tables" / "table4_error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "tables" / "table4_error_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["section", "class", "model", "gt_or_tp", "tp_or_fn", "fn_or_fp_bg",
                         "fp_bg_or_fp_loc", "fp_loc_or_fp_dup", "extra"])
        writer.writerows(rows)


def fig_per_class(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75))
    width = 0.26
    x = range(len(CLASS_ORDER))
    for ax, metric in zip(axes, ["mAP50", "mAP50-95"]):
        for idx, key in enumerate(MAIN):
            means = [data[key]["per_class"][c][metric][0] for c in CLASS_ORDER]
            stds = [data[key]["per_class"][c][metric][1] for c in CLASS_ORDER]
            ax.bar([i + (idx - 1) * width for i in x], means, width,
                   yerr=stds, capsize=2.5, label=data[key]["label"], color=COLORS[key],
                   edgecolor="white", linewidth=0.6, error_kw={"lw": 0.8, "ecolor": "#444444"})
        ax.set_xticks(list(x))
        ax.set_xticklabels([c.replace("_", "\n") for c in CLASS_ORDER], fontsize=7)
        ax.set_ylabel(metric, fontsize=8)
        ax.set_title(f"Per-class {metric} (mean$\\pm$std, 5 seeds)", fontsize=8)
        ax.set_ylim(0, 1.0 if metric == "mAP50" else 0.75)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig1_per_class_map.png", dpi=300)
    plt.close(fig)


def read_curve(tag: str) -> tuple[list[int], list[float], list[float]]:
    path = RUNS / RUN_DIR.get(tag, tag) / "results.csv"
    epochs, map50, map5095 = [], [], []
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        keys = reader.fieldnames or []
        k50 = next(k for k in keys if "mAP50(B)" in k)
        k5095 = next(k for k in keys if "mAP50-95(B)" in k)
        for row in reader:
            epochs.append(int(float(row["epoch"])))
            map50.append(float(row[k50]))
            map5095.append(float(row[k5095]))
    return epochs, map50, map5095


def smooth(values: list[float], window: int = 7) -> list[float]:
    half = window // 2
    return [statistics.mean(values[max(0, i - half):min(len(values), i + half + 1)])
            for i in range(len(values))]


def fig_curves(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75))
    for key in MAIN:
        series50, series5095, epochs = [], [], None
        for tag in data[key]["tags"]:
            epochs, map50, map5095 = read_curve(tag)
            series50.append(map50)
            series5095.append(map5095)
        for ax, series, title in zip(axes, [series50, series5095], ["mAP50", "mAP50-95"]):
            n = min(len(s) for s in series)
            raw_means = [statistics.mean([s[i] for s in series]) for i in range(n)]
            raw_stds = [statistics.stdev([s[i] for s in series]) if len(series) > 1 else 0.0 for i in range(n)]
            means, stds = smooth(raw_means), smooth(raw_stds)
            xs = epochs[:n]
            ax.plot(xs, means, color=COLORS[key], linewidth=1.5, label=data[key]["label"])
            ax.fill_between(xs, [m - s for m, s in zip(means, stds)],
                            [m + s for m, s in zip(means, stds)], color=COLORS[key], alpha=0.16, linewidth=0)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylabel(title, fontsize=8)
            ax.set_title(f"Validation {title} (mean$\\pm$std, 7-epoch MA)", fontsize=8)
            ax.grid(alpha=0.25, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig2_training_curves.png", dpi=300)
    plt.close(fig)


def fig_tradeoff(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    offsets = {"baseline": (-46, -14), "wiou": (8, 6), "caa": (8, -16),
               "cbam": (8, 6), "light": (8, 6), "ema": (8, -16),
               "baseline_mw": (8, -24), "baseline_pt": (-78, 6)}
    for key in ORDER_ALL:
        entry = data[key]
        x, y = entry["latency"][0], entry["overall"]["mAP50-95"][0]
        ax.errorbar(x, y, yerr=entry["overall"]["mAP50-95"][1], xerr=entry["latency"][1],
                    fmt="o", markersize=7, capsize=3, color=COLORS[key], ecolor=COLORS[key],
                    alpha=0.95, label=f"{entry['label']} (n={entry['n']})")
        ax.annotate(f"{x:.2f} ms, {y:.3f}", (x, y),
                    textcoords="offset points", xytext=offsets[key], fontsize=6.5, color=COLORS[key])
    ax.set_xlabel("Latency (ms, batch=1)", fontsize=8)
    ax.set_ylabel("mAP50-95", fontsize=8)
    ax.set_title("Accuracy vs. latency (mAP mean$\\pm$std)", fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.margins(x=0.22, y=0.22)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig3_accuracy_latency.png", dpi=300)
    plt.close(fig)


def fig_error_composition() -> None:
    fp = load_json(ANALYSIS / "fp_summary.json")
    tags = [t for t in ["baseline", "ema", "cbam"] if t in fp]
    labels = {"baseline": "Baseline", "ema": "EMA", "cbam": "CBAM"}
    comp_colors = {"fp_bg": "#C44E52", "fp_loc": "#DD8452", "fp_cls": "#8172B3", "fp_dup": "#8C8C8C"}
    comp_names = {"fp_bg": "FP background", "fp_loc": "FP localization",
                  "fp_cls": "FP classification", "fp_dup": "FP duplicate"}

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75))
    x = range(len(tags))
    width = 0.36
    tp = [fp[t]["overall"]["tp"] for t in tags]
    fn = [fp[t]["overall"]["fn"] for t in tags]
    axes[0].bar([i - width / 2 for i in x], tp, width, label="TP", color="#55A868")
    axes[0].bar([i + width / 2 for i in x], fn, width, label="FN (missed)", color="#4C72B0")
    for i, (a, b) in enumerate(zip(tp, fn)):
        axes[0].text(i - width / 2, a + 5, str(a), ha="center", fontsize=8)
        axes[0].text(i + width / 2, b + 5, str(b), ha="center", fontsize=8)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([labels[t] for t in tags], fontsize=8)
    axes[0].set_ylabel("Count (360 val images, 834 GT)", fontsize=8)
    axes[0].set_title("True positives vs. missed defects", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].grid(axis="y", alpha=0.25, linewidth=0.6)
    axes[0].set_axisbelow(True)

    bottoms = [0] * len(tags)
    for key in FP_KEYS:
        values = [fp[t]["overall"][key] for t in tags]
        axes[1].bar(list(x), values, 0.5, bottom=bottoms, label=comp_names[key], color=comp_colors[key])
        for i, (v, b) in enumerate(zip(values, bottoms)):
            if v >= 8:
                axes[1].text(i, b + v / 2, str(v), ha="center", va="center", fontsize=8, color="white")
        bottoms = [b + v for b, v in zip(bottoms, values)]
    for i, total in enumerate(bottoms):
        axes[1].text(i, total + 5, str(total), ha="center", fontsize=8)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([labels[t] for t in tags], fontsize=8)
    axes[1].set_ylim(0, max(bottoms) * 1.3)
    axes[1].set_ylabel("False positives", fontsize=8)
    axes[1].set_title("FP decomposition by error type", fontsize=8)
    axes[1].legend(frameon=False, fontsize=6.5, loc="upper right")
    axes[1].grid(axis="y", alpha=0.25, linewidth=0.6)
    axes[1].set_axisbelow(True)
    for ax in axes:
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig4_error_composition.png", dpi=300)
    plt.close(fig)


def main() -> None:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
    })
    data = collect()
    write_overall(data)
    write_per_class(data)
    write_efficiency(data)
    write_error_analysis(data)
    fig_per_class(data)
    fig_curves(data)
    fig_tradeoff(data)
    fig_error_composition()
    print("[done] results/paper/{tables,figures}: table1-4, fig1-4 (fig5 由 attention_maps.py 生成)")


if __name__ == "__main__":
    main()
