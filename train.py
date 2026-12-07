"""Train the models of the paper.

Protocols (Section 3.7):
  * single-stage  - baseline, CBAM, SimAM: 90 epochs from COCO-pretrained YOLOv8m, AdamW, lr0 0.005.
  * optimized     - grayscale baseline trained with the three-stage recipe
                    (frozen-backbone warm-up -> full fine-tuning -> low-LR refinement).

Examples
  python train.py --model baseline --data configs/vindr.yaml --seed 42
  python train.py --model cbam     --data configs/vindr.yaml --seed 123
  python train.py --model optimized --data configs/vindr.yaml --seed 3407
  python train.py --model simam --data configs/vindr.yaml --subset data/vindr_yolo/subsets/train_25.txt
"""

import argparse
from pathlib import Path

import torch
import yaml

from cxr.models import build_model
from ultralytics import YOLO

# Settings shared by every run: chest X-rays are grayscale and have a fixed orientation,
# so HSV jitter, vertical flips and mosaic are disabled.
XRAY_AUG = dict(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, flipud=0.0, mosaic=0.0)

SINGLE_STAGE = dict(epochs=90, imgsz=640, batch=16, optimizer="AdamW", lr0=0.005, patience=30, **XRAY_AUG)

OPTIMIZED_COMMON = dict(
    imgsz=640, batch=16, workers=8, deterministic=True, optimizer="AdamW", cos_lr=True,
    dropout=0.3, amp=True, weight_decay=0.001, warmup_epochs=3.0, bgr=0.0, perspective=0.0,
    mixup=0.0, copy_paste=0.0, close_mosaic=10, fliplr=0.5, auto_augment="randaugment",
    plots=True, **XRAY_AUG,
)
OPTIMIZED_STAGES = {
    # Stage 1: first 10 backbone layers frozen, head adapts to the CXR domain.
    "stage1": dict(epochs=20, freeze=10, lr0=0.001, lrf=0.1, patience=10,
                   degrees=3.0, translate=0.03, scale=0.2, shear=0.0, erasing=0.2),
    # Stage 2: all layers trainable, stronger geometric augmentation.
    "stage2": dict(epochs=100, freeze=0, lr0=0.0005, lrf=0.005, patience=30,
                   degrees=12.0, translate=0.12, scale=0.6, shear=3.0, erasing=0.5),
    # Stage 3: low learning rate refinement with milder augmentation.
    "stage3": dict(epochs=80, freeze=0, lr0=0.00008, lrf=0.01, patience=25,
                   degrees=5.0, translate=0.05, scale=0.25, shear=0.0, erasing=0.15),
}


def subset_yaml(data: str, subset: str, out_dir: Path) -> str:
    """Write a copy of the data YAML whose training split is the image list ``subset``."""
    cfg = yaml.safe_load(open(data))
    cfg["path"] = str(Path(cfg["path"]).resolve())  # relative paths are taken from the working directory
    cfg["train"] = str(Path(subset).resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"data_{Path(subset).stem}.yaml"
    yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
    return str(out)


def train_single_stage(kind, data, seed, project, name, device):
    model = build_model(kind)
    model.train(data=data, seed=seed, project=str(Path(project).resolve()), name=name, exist_ok=True, device=device, **SINGLE_STAGE)


def train_optimized(data, seed, project, name, device):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    save = Path(project).resolve() / name
    weights = "yolov8m.pt"
    for stage, params in OPTIMIZED_STAGES.items():
        model = YOLO(weights)
        model.train(data=data, seed=seed, project=str(save), name=stage, exist_ok=True,
                    device=device, **OPTIMIZED_COMMON, **params)
        weights = str(Path(model.trainer.save_dir) / "weights" / "best.pt")
    print(f"Final weights: {weights}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["baseline", "cbam", "cbam_min", "simam", "optimized"])
    ap.add_argument("--data", default="configs/vindr.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--subset", help="text file with training image paths (data-size experiments)")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", help="run name (default: <model>_s<seed>[_<subset>])")
    ap.add_argument("--device", default=None, help="e.g. 0, 'cpu' (default: auto)")
    args = ap.parse_args()

    data = args.data
    tag = f"{args.model}_s{args.seed}"
    if args.subset:
        data = subset_yaml(args.data, args.subset, Path(args.project) / "_data")
        tag += f"_{Path(args.subset).stem}"
    name = args.name or tag

    if args.model == "optimized":
        train_optimized(data, args.seed, args.project, name, args.device)
    else:
        train_single_stage(args.model, data, args.seed, args.project, name, args.device)


if __name__ == "__main__":
    main()
