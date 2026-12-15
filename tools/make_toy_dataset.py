#!/usr/bin/env python
"""Generate a tiny synthetic dataset (coloured rectangles) in COCO format.

Only for smoke-testing the pipeline end to end without downloading real data.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from rsd.classes import CLASSES, NAME_TO_ID  # noqa: E402

COLORS = {1: (220, 50, 50), 2: (50, 180, 60), 3: (60, 80, 220), 4: (230, 200, 40), 5: (180, 60, 200), 6: (60, 200, 200)}


def make_sample(rng, width, height):
    img = Image.new("RGB", (width, height), (90, 90, 90))
    draw = ImageDraw.Draw(img)
    anns = []
    for _ in range(rng.randint(1, 4)):
        cid = rng.randint(1, len(CLASSES))
        bw, bh = rng.randint(30, 90), rng.randint(30, 90)
        x, y = rng.randint(0, width - bw - 1), rng.randint(0, height - bh - 1)
        draw.rectangle([x, y, x + bw, y + bh], fill=COLORS[cid])
        anns.append((cid, [x, y, bw, bh]))
    return img, anns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/toy"))
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-val", type=int, default=8)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    categories = [{"id": NAME_TO_ID[n], "name": n} for n in CLASSES]
    img_id, ann_id = 1, 1
    for split, n in (("train", args.n_train), ("val", args.n_val)):
        images, annotations = [], []
        for _ in range(n):
            img, anns = make_sample(rng, args.width, args.height)
            fname = f"{img_id:05d}.png"
            img.save(args.out / "images" / fname)
            images.append({"id": img_id, "file_name": fname, "width": args.width, "height": args.height})
            for cid, (x, y, w, h) in anns:
                annotations.append(
                    {"id": ann_id, "image_id": img_id, "category_id": cid, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0}
                )
                ann_id += 1
            img_id += 1
        (args.out / f"{split}.json").write_text(
            json.dumps({"images": images, "annotations": annotations, "categories": categories})
        )
        print(f"{split}: {n} images")


if __name__ == "__main__":
    main()
