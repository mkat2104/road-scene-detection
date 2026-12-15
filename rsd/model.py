"""Model factory: torchvision Faster R-CNN with a new box predictor head."""
import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .classes import CLASSES

ARCHS = {
    # accurate, heavier
    "fasterrcnn_resnet50_fpn_v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
    # fast, lighter (good for CPU / quick experiments)
    "fasterrcnn_mobilenet_v3_large_fpn": (
        fasterrcnn_mobilenet_v3_large_fpn,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
    ),
}


def build_model(arch="fasterrcnn_resnet50_fpn_v2", num_classes=len(CLASSES), pretrained=True, min_size=480, max_size=1600):
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch '{arch}'. Choose from: {list(ARCHS)}")
    builder, weights = ARCHS[arch]
    # weights_backbone=None stops torchvision from silently downloading backbone weights
    model = builder(
        weights=weights if pretrained else None,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)  # +1 background
    return model


def load_model_from_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], pretrained=False, min_size=cfg["min_size"], max_size=cfg["max_size"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg
