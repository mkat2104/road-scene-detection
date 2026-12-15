"""Training and evaluation loops."""
import math
import sys
import time

import torch
from torchmetrics.detection import MeanAveragePrecision

from .classes import ID_TO_NAME


def _to_device(images, targets, device):
    images = [im.to(device, non_blocking=True) for im in images]
    targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]
    return images, targets


def train_one_epoch(model, optimizer, loader, device, epoch, scaler=None, print_freq=20, grad_clip=10.0):
    model.train()
    warmup = None
    if epoch == 0:  # short linear LR warm-up stabilises the first iterations
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-3, total_iters=max(1, min(500, len(loader) - 1))
        )

    total, n, t0 = 0.0, 0, time.time()
    for i, (images, targets) in enumerate(loader):
        images, targets = _to_device(images, targets, device)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            losses = model(images, targets)
            loss = sum(losses.values())

        if not math.isfinite(loss.item()):
            print(f"Loss is {loss.item()}, stopping. Components: { {k: v.item() for k, v in losses.items()} }")
            sys.exit(1)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        if warmup is not None:
            warmup.step()

        total += loss.item()
        n += 1
        if i % print_freq == 0:
            print(
                f"epoch {epoch} [{i}/{len(loader)}] loss {loss.item():.4f} "
                f"lr {optimizer.param_groups[0]['lr']:.5f} ({time.time() - t0:.0f}s)"
            )
    return total / max(n, 1)


@torch.inference_mode()
def evaluate(model, loader, device):
    """COCO-style mAP via torchmetrics. Returns a JSON-friendly dict."""
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    for images, targets in loader:
        outputs = model([im.to(device) for im in images])
        preds = [{k: v.detach().cpu() for k, v in o.items()} for o in outputs]
        gts = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds, gts)
    res = metric.compute()

    out = {k: v.item() for k, v in res.items() if torch.is_tensor(v) and v.ndim == 0}
    classes = torch.atleast_1d(res["classes"]).tolist()
    out["per_class_ap"] = {
        ID_TO_NAME[c]: ap for c, ap in zip(classes, torch.atleast_1d(res["map_per_class"]).tolist())
    }
    out["per_class_ar100"] = {
        ID_TO_NAME[c]: ar for c, ar in zip(classes, torch.atleast_1d(res["mar_100_per_class"]).tolist())
    }
    return out
