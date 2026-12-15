#!/usr/bin/env python
"""Evaluate a trained checkpoint (COCO mAP, per-class AP)."""
import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from rsd.dataset import CocoDetection, collate_fn
from rsd.engine import evaluate
from rsd.model import load_model_from_checkpoint
from rsd.utils import get_device


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--ann", required=True, help="COCO json to evaluate on")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="where to write metrics json")
    args = ap.parse_args()

    device = get_device(args.device)
    model, _ = load_model_from_checkpoint(args.checkpoint, device)
    ds = CocoDetection(args.image_dir, args.ann, train=False, limit=args.limit)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)

    metrics = evaluate(model, loader, device)
    print(f"mAP@[.5:.95] {metrics['map']:.4f} | mAP@.5 {metrics['map_50']:.4f} | mAP@.75 {metrics['map_75']:.4f}")
    print(f"{'class':<12}{'AP':>8}{'AR@100':>10}")
    for name, ap_val in metrics["per_class_ap"].items():
        print(f"{name:<12}{ap_val:>8.4f}{metrics['per_class_ar100'][name]:>10.4f}")

    out = Path(args.out) if args.out else Path(args.checkpoint).with_name("eval_metrics.json")
    out.write_text(json.dumps(metrics, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
