#!/usr/bin/env python
"""Fine-tune Faster R-CNN on a COCO-format road-scene dataset."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rsd.classes import CLASSES
from rsd.dataset import CocoDetection, collate_fn
from rsd.engine import evaluate, train_one_epoch
from rsd.model import ARCHS, build_model
from rsd.utils import get_device, save_checkpoint, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--train-ann", required=True)
    ap.add_argument("--val-ann", required=True)
    ap.add_argument("--arch", default="fasterrcnn_resnet50_fpn_v2", choices=list(ARCHS))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-size", type=int, default=480, help="shorter image side after resize")
    ap.add_argument("--max-size", type=int, default=1600, help="longer image side cap")
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    ap.add_argument("--no-pretrained", action="store_true", help="skip COCO-pretrained weights")
    ap.add_argument("--resume", default=None, help="path to last.pt to resume from")
    ap.add_argument("--limit", type=int, default=0, help="use only first N images (debugging)")
    ap.add_argument("--out-dir", default="runs/exp")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")

    train_ds = CocoDetection(args.image_dir, args.train_ann, train=True, limit=args.limit)
    val_ds = CocoDetection(args.image_dir, args.val_ann, train=False, limit=args.limit)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate_fn, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn, pin_memory=pin
    )
    print(f"train images: {len(train_ds)} | val images: {len(val_ds)}")

    model = build_model(
        args.arch, num_classes=len(CLASSES), pretrained=not args.no_pretrained, min_size=args.min_size, max_size=args.max_size
    ).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if (args.amp and device.type == "cuda") else None

    config = {
        "arch": args.arch,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "classes": CLASSES,
    }
    start_epoch, best_map, history = 0, -1.0, []
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_map = ckpt["epoch"] + 1, ckpt["best_map"]
        hist_path = out_dir / "history.json"
        if hist_path.exists():
            history = json.loads(hist_path.read_text())
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch, scaler)
        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        print(
            f"== epoch {epoch}: train_loss {train_loss:.4f} | "
            f"mAP {metrics['map']:.4f} | mAP50 {metrics['map_50']:.4f} | mAP75 {metrics['map_75']:.4f}"
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, epoch, best_map, config)
        if metrics["map"] > best_map:
            best_map = metrics["map"]
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, epoch, best_map, config)
            print(f"   new best mAP {best_map:.4f} -> saved best.pt")


if __name__ == "__main__":
    main()
