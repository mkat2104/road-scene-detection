#!/usr/bin/env python
"""Run a trained detector on an image or a folder of images."""
import argparse
import json
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.utils import draw_bounding_boxes

from rsd.classes import ID_TO_NAME
from rsd.model import load_model_from_checkpoint
from rsd.utils import get_device

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--source", required=True, help="image file or directory")
    ap.add_argument("--out-dir", default="runs/infer")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--max-images", type=int, default=0, help="0 = all")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    model, _ = load_model_from_checkpoint(args.checkpoint, device)

    src = Path(args.source)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS) if src.is_dir() else [src]
    if args.max_images:
        paths = paths[: args.max_images]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for p in paths:
        img = TF.to_tensor(Image.open(p).convert("RGB"))
        pred = model([img.to(device)])[0]
        keep = pred["scores"] >= args.score_thresh
        boxes = pred["boxes"][keep].cpu()
        labels = pred["labels"][keep].cpu().tolist()
        scores = pred["scores"][keep].cpu().tolist()

        results[p.name] = [
            {"class": ID_TO_NAME[l], "score": round(s, 4), "box_xyxy": [round(v, 1) for v in b.tolist()]}
            for l, s, b in zip(labels, scores, boxes)
        ]
        if len(boxes):
            canvas = draw_bounding_boxes(
                (img * 255).byte(),
                boxes,
                labels=[f"{ID_TO_NAME[l]} {s:.2f}" for l, s in zip(labels, scores)],
                colors=[PALETTE[l % len(PALETTE)] for l in labels],
                width=2,
            )
        else:
            canvas = (img * 255).byte()
        TF.to_pil_image(canvas).save(out_dir / f"{p.stem}_det.png")
        print(f"{p.name}: {len(boxes)} detections")

    (out_dir / "detections.json").write_text(json.dumps(results, indent=2))
    print(f"saved annotated images + detections.json to {out_dir}")


if __name__ == "__main__":
    main()
