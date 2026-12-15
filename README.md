# Road Scene Object Detection

Detect vehicles, pedestrians and cyclists in road scenes with PyTorch.
Fine-tunes a COCO-pretrained Faster R-CNN (torchvision) on KITTI and covers the full workflow:
dataset preprocessing, training, COCO-style evaluation (mAP) and inference with visualisation.

**Classes:** car, van, truck, pedestrian, cyclist, tram
(KITTI `Person_sitting` is merged into pedestrian; `Misc` and `DontCare` are dropped.)

## Project layout

```
rsd/                  library code
  classes.py          class list + KITTI label mapping
  dataset.py          COCO-format Dataset, flip + colour-jitter augmentation
  model.py            Faster R-CNN factory (ResNet-50 FPN v2 or MobileNetV3 FPN)
  engine.py           train loop (AMP, warm-up, grad clipping) and mAP evaluation
tools/
  prepare_kitti.py    KITTI labels -> COCO json (train/val split)
  make_toy_dataset.py synthetic data for a quick end-to-end smoke test
train.py              training entry point
evaluate.py           mAP / per-class AP for a checkpoint
infer.py              run on images, save annotated output + detections.json
```

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data (KITTI 2D object detection)

Download "left color images" and "training labels" from the KITTI object benchmark
(https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d), extract so you have:

```
/data/kitti/training/image_2/*.png
/data/kitti/training/label_2/*.txt
```

Convert to COCO format and split:

```bash
python tools/prepare_kitti.py --kitti-root /data/kitti --out data/kitti_coco
```

KITTI is licensed for non-commercial use. Frames come from continuous drives, so the default
random split leaks near-duplicate frames into validation; use `--split contiguous` for a stricter check.

## 3. Train

```bash
python train.py \
  --image-dir /data/kitti/training/image_2 \
  --train-ann data/kitti_coco/train.json \
  --val-ann data/kitti_coco/val.json \
  --epochs 12 --batch-size 4 --amp
```

Outputs in `runs/exp/`: `best.pt`, `last.pt` (resumable with `--resume`), `history.json` (loss + mAP per epoch).
Use `--arch fasterrcnn_mobilenet_v3_large_fpn` for a much lighter model.

## 4. Evaluate

```bash
python evaluate.py --checkpoint runs/exp/best.pt \
  --image-dir /data/kitti/training/image_2 --ann data/kitti_coco/val.json
```

Prints mAP@[.5:.95], mAP@.5, mAP@.75 and per-class AP/AR.

## 5. Inference

```bash
python infer.py --checkpoint runs/exp/best.pt --source path/to/image_or_folder --score-thresh 0.5
```

## Quick smoke test (no download)

```bash
python tools/make_toy_dataset.py --out data/toy
python train.py --image-dir data/toy/images --train-ann data/toy/train.json --val-ann data/toy/val.json \
  --epochs 1 --batch-size 2 --workers 0 --no-pretrained \
  --arch fasterrcnn_mobilenet_v3_large_fpn --min-size 240 --max-size 400 --out-dir runs/toy
```

## Ideas to extend it

- Add BDD100K (more weather/night diversity): write a converter next to `prepare_kitti.py` that emits the same COCO json.
- Compare architectures (YOLO via `ultralytics`, RetinaNet, DETR) on the same split.
- Stronger augmentation (random scale/crop, mosaic) and an ablation table of what helped.
- Error analysis: AP by object size and occlusion, confusion between car/van/truck.
- Video inference, ONNX export, and a small Gradio/Streamlit demo.
- TensorBoard / Weights & Biases logging.
