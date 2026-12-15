#!/usr/bin/env python
"""Convert KITTI 2D object detection labels into COCO-format train/val JSON.

Expected input layout:
    <kitti-root>/training/image_2/000000.png ...
    <kitti-root>/training/label_2/000000.txt ...

Output: <out>/train.json and <out>/val.json (file_name is relative to image_2).

Note: KITTI frames come from continuous driving sequences, so a random split
puts near-duplicate neighbouring frames in both train and val. Fine for a
first project; for stricter evaluation use --split contiguous.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from rsd.classes import CLASSES, KITTI_MAP, NAME_TO_ID  # noqa: E402


def parse_label_file(path):
    objs = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 8:
            continue
        name = KITTI_MAP.get(parts[0])
        if name is None:  # Misc / DontCare
            continue
        x1, y1, x2, y2 = map(float, parts[4:8])
        w, h = x2 - x1, y2 - y1
        if w < 1 or h < 1:
            continue
        objs.append((NAME_TO_ID[name], [x1, y1, w, h]))
    return objs


def build_coco(stems, image_dir, label_dir):
    images, annotations = [], []
    ann_id = 1
    for img_id, stem in enumerate(stems, start=1):
        img_path = image_dir / f"{stem}.png"
        with Image.open(img_path) as im:
            width, height = im.size
        images.append({"id": img_id, "file_name": img_path.name, "width": width, "height": height})
        label_path = label_dir / f"{stem}.txt"
        if not label_path.exists():
            continue
        for cat_id, (x, y, w, h) in parse_label_file(label_path):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    categories = [{"id": NAME_TO_ID[n], "name": n} for n in CLASSES]
    return {"images": images, "annotations": annotations, "categories": categories}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--split", choices=["random", "contiguous"], default="random")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    image_dir = args.kitti_root / "training" / "image_2"
    label_dir = args.kitti_root / "training" / "label_2"
    stems = sorted(p.stem for p in image_dir.glob("*.png"))
    if not stems:
        sys.exit(f"No .png images found in {image_dir}")

    n_val = int(len(stems) * args.val_frac)
    if args.split == "random":
        random.Random(args.seed).shuffle(stems)
        val_stems, train_stems = sorted(stems[:n_val]), sorted(stems[n_val:])
    else:
        train_stems, val_stems = stems[: len(stems) - n_val], stems[len(stems) - n_val :]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train_stems), ("val", val_stems)):
        coco = build_coco(split, image_dir, label_dir)
        (args.out / f"{name}.json").write_text(json.dumps(coco))
        counts = {c["name"]: 0 for c in coco["categories"]}
        id2name = {c["id"]: c["name"] for c in coco["categories"]}
        for a in coco["annotations"]:
            counts[id2name[a["category_id"]]] += 1
        print(f"{name}: {len(coco['images'])} images, {len(coco['annotations'])} boxes  {counts}")
    print(f"\nImages dir for training: {image_dir}")


if __name__ == "__main__":
    main()
