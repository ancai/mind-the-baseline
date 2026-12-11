"""把 GC10-DET 的 VOC 标注转换成 YOLO 格式，并固定 8:2 划分。

用法：
    python datasets/build_gc10.py --voc-root /tmp/gc10/GC10-DET-VOC-main/VOC2007

输出：
    datasets/GC10-DET/images/{train,val}/   （硬链接，失败则复制）
    datasets/GC10-DET/labels/{train,val}/
    splits/gc10-det-8-2-seed42.json
    gc10-det.yml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# 该 VOC 仓库的类别名带序号前缀；10_yaozhe 是 10_yaozhed 的标注笔误，合并；
# 孤立的 "d"（1 个实例）视为噪声丢弃。顺序按官方 1..10 编号。
CLASS_MAP = {
    "1_chongkong": "punch",
    "2_hanfeng": "weld_line",
    "3_yueyawan": "crescent_gap",
    "4_shuiban": "water_spot",
    "5_youban": "oil_spot",
    "6_siban": "silk_spot",
    "7_yiwu": "inclusion",
    "8_yahen": "rolled_pit",
    "9_zhehen": "crease",
    "10_yaozhed": "waist_folding",
    "10_yaozhe": "waist_folding",
}
CLASSES = [
    "punch",
    "weld_line",
    "crescent_gap",
    "water_spot",
    "oil_spot",
    "silk_spot",
    "inclusion",
    "rolled_pit",
    "crease",
    "waist_folding",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 GC10-DET YOLO 数据集")
    parser.add_argument("--voc-root", default="/tmp/gc10/GC10-DET-VOC-main/VOC2007")
    parser.add_argument("--out", default="datasets/GC10-DET")
    parser.add_argument("--manifest", default="splits/gc10-det-8-2-seed42.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    return parser.parse_args()


def digest(names: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode("utf-8")).hexdigest()


def read_voc(xml_path: Path) -> tuple[int, int, list[tuple[str, float, float, float, float]]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width")))
    height = int(float(size.findtext("height")))
    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip()
        box = obj.find("bndbox")
        objects.append(
            (
                name,
                float(box.findtext("xmin")),
                float(box.findtext("ymin")),
                float(box.findtext("xmax")),
                float(box.findtext("ymax")),
            )
        )
    return width, height, objects


def main() -> None:
    args = parse_args()
    voc = Path(args.voc_root).expanduser()
    images_dir = voc / "JPEGImages"
    ann_dir = voc / "Annotations"
    out = Path(args.out)
    manifest_path = Path(args.manifest)

    parsed = {}
    unknown: dict[str, int] = {}
    for xml in sorted(ann_dir.glob("*.xml")):
        width, height, objects = read_voc(xml)
        kept = []
        for name, xmin, ymin, xmax, ymax in objects:
            if name not in CLASS_MAP:
                unknown[name] = unknown.get(name, 0) + 1
                continue
            kept.append((CLASS_MAP[name], xmin, ymin, xmax, ymax))
        parsed[xml.stem] = (width, height, kept)
    if unknown:
        print(f"[warn] 丢弃未知类别实例: {unknown}")

    class_id = {name: index for index, name in enumerate(CLASSES)}
    print(f"[classes] {len(CLASSES)}: {CLASSES}")

    images = {
        path.stem: path
        for path in sorted(images_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS and not path.name.startswith("._")
    }
    stems = sorted(images)
    shuffled = stems.copy()
    random.Random(args.seed).shuffle(shuffled)
    n_val = int(round(len(shuffled) * args.val_ratio))
    splits = {"val": sorted(shuffled[:n_val]), "train": sorted(shuffled[n_val:])}
    print(f"[match] images={len(stems)} annotations={len(parsed)} "
          f"unmatched_xml={len(set(parsed) - set(stems))}")

    instance_count = {name: 0 for name in CLASSES}
    missing = 0
    for split, split_stems in splits.items():
        image_out = out / "images" / split
        label_out = out / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for stem in split_stems:
            source = images[stem]
            target = image_out / source.name
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)

            label_lines = []
            if stem in parsed:
                width, height, objects = parsed[stem]
                for name, xmin, ymin, xmax, ymax in objects:
                    cx = (xmin + xmax) / 2 / width
                    cy = (ymin + ymax) / 2 / height
                    bw = (xmax - xmin) / width
                    bh = (ymax - ymin) / height
                    cx, bw = min(max(cx, 0.0), 1.0), min(max(bw, 0.0), 1.0)
                    cy, bh = min(max(cy, 0.0), 1.0), min(max(bh, 0.0), 1.0)
                    if bw <= 0 or bh <= 0:
                        continue
                    label_lines.append(f"{class_id[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    instance_count[name] += 1
            else:
                missing += 1
            (label_out / f"{stem}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        print(f"[ok] {split}: {len(split_stems)} 张")

    all_names = [images[stem].name for stem in stems]
    manifest = {
        "dataset": "GC10-DET",
        "source": str(voc),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "total": len(all_names),
        "counts": {split: len(split_stems) for split, split_stems in splits.items()},
        "classes": CLASSES,
        "class_map": CLASS_MAP,
        "dropped_unknown": unknown,
        "instances": instance_count,
        "images_without_annotation": missing,
        "sha256": digest(all_names),
        "splits": {
            split: [images[stem].name for stem in split_stems]
            for split, split_stems in splits.items()
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    yml = [
        "path: ./datasets/GC10-DET # 数据集根目录",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASSES)}",
        "names:",
        "  [",
    ]
    yml += [f'    "{name}",' for name in CLASSES]
    yml += ["  ]", ""]
    Path("gc10-det.yml").write_text("\n".join(yml), encoding="utf-8")

    print(
        f"[manifest] {manifest_path} train={manifest['counts']['train']} "
        f"val={manifest['counts']['val']} sha256={manifest['sha256'][:12]} "
        f"no_ann={missing}"
    )
    print(f"[instances] {instance_count}")


if __name__ == "__main__":
    main()
