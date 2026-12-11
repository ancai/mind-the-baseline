"""固定数据集划分，并物化 YOLO 的 images/labels 目录结构。

两种用法：
1. 从原始平铺目录生成划分并复制：
       python datasets/build_dataset.py
2. 从现有 datasets/ 反向冻结当前划分（不复制文件）：
       python datasets/build_dataset.py --from-existing

manifest 一旦生成即为唯一划分依据，后续实验不要重新随机划分。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="固定并物化数据集划分")
    parser.add_argument("--manifest", default="splits/neu-det-8-2-seed42.json")
    parser.add_argument("--images-dir", default="~/data/NEU-DET/all_images")
    parser.add_argument("--labels-dir", default="~/data/NEU-DET/all_labels")
    parser.add_argument("--out", default="datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--from-existing", action="store_true", help="从已划分目录冻结 manifest")
    parser.add_argument("--manifest-only", action="store_true", help="只写 manifest，不复制文件")
    return parser.parse_args()


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTS
        and not path.name.startswith("._")
        and path.name != ".DS_Store"
    )


def digest(names: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode("utf-8")).hexdigest()


def build_from_existing(out: Path) -> dict[str, list[str]]:
    return {
        split: [path.name for path in list_images(out / "images" / split)]
        for split in ("train", "val")
    }


def build_from_source(images_dir: Path, seed: int, val_ratio: float) -> dict[str, list[str]]:
    names = [path.name for path in list_images(images_dir)]
    shuffled = names.copy()
    random.Random(seed).shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_ratio))
    return {"val": sorted(shuffled[:n_val]), "train": sorted(shuffled[n_val:])}


def materialize(
    splits: dict[str, list[str]], images_dir: Path, labels_dir: Path, out: Path
) -> None:
    for split in ("train", "val"):
        image_out = out / "images" / split
        label_out = out / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        missing = 0
        for name in splits[split]:
            source_image = images_dir / name
            source_label = labels_dir / f"{Path(name).stem}.txt"
            shutil.copy2(source_image, image_out / name)
            if source_label.exists():
                shutil.copy2(source_label, label_out / source_label.name)
            else:
                missing += 1
        if missing:
            print(f"[warn] {split}: {missing} 张图片缺少标签")
        print(f"[ok] {split}: {len(splits[split])} 张")


def main() -> None:
    args = parse_args()
    out = Path(args.out).expanduser()
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if args.from_existing:
        splits = build_from_existing(out)
        source = "frozen from existing datasets/"
        images_dir = labels_dir = None
    else:
        images_dir = Path(args.images_dir).expanduser()
        labels_dir = Path(args.labels_dir).expanduser()
        splits = build_from_source(images_dir, args.seed, args.val_ratio)
        source = str(images_dir)

    all_names = splits["train"] + splits["val"]
    manifest = {
        "dataset": "NEU-DET",
        "source": source,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "total": len(all_names),
        "counts": {split: len(names) for split, names in splits.items()},
        "sha256": digest(all_names),
        "splits": splits,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[manifest] {manifest_path} train={manifest['counts']['train']} "
        f"val={manifest['counts']['val']} sha256={manifest['sha256'][:12]}"
    )

    if not args.manifest_only and not args.from_existing:
        materialize(splits, images_dir, labels_dir, out)
        print(f"[dataset] {out}")


if __name__ == "__main__":
    main()
