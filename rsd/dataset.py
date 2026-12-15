"""COCO-format detection dataset (boxes are [x, y, w, h] in the JSON)."""
import json
import os
import random
from collections import defaultdict

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


class CocoDetection(Dataset):
    def __init__(self, image_dir, ann_file, train=False, hflip_p=0.5, color_jitter=True, limit=0):
        with open(ann_file) as f:
            data = json.load(f)
        self.image_dir = image_dir
        self.train = train
        self.hflip_p = hflip_p
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.05) if (train and color_jitter) else None

        self.images = sorted(data["images"], key=lambda im: im["id"])
        if limit:
            self.images = self.images[:limit]
        self.anns = defaultdict(list)
        for a in data["annotations"]:
            self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img = Image.open(os.path.join(self.image_dir, info["file_name"])).convert("RGB")
        if self.jitter is not None:
            img = self.jitter(img)
        img = TF.to_tensor(img)

        anns = self.anns[info["id"]]
        boxes = torch.tensor(
            [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)],
            dtype=torch.float32,
        ).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)

        if self.train and random.random() < self.hflip_p:
            width = img.shape[-1]
            img = img.flip(-1)
            if len(boxes):
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

        target = {"boxes": boxes, "labels": labels, "image_id": torch.tensor(info["id"])}
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))
