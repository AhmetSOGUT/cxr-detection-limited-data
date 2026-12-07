# Chest X-ray Object Detection Under Limited Data

Code for the paper

> **A Systematic Evaluation of Attention Mechanisms, Label Fusion, and Preprocessing Strategies for Chest X-ray Object Detection Under Limited Data**
> Ahmet Söğüt, Hamdi Yalın Yalıç, Alaettin Uçan, Murat Dörterler
> *Journal of X-Ray Science and Technology* (accepted, in press) — DOI: [10.1177/08953996261516161](https://doi.org/10.1177/08953996261516161)

The study takes a fixed YOLOv8m detector and measures, one factor at a time, what actually helps on the 4,394 box-annotated images of [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) (14 thoracic findings): label fusion of the three radiologists' boxes, attention modules (CBAM, SimAM), multi-channel contrast preprocessing, and a staged training recipe. Results are repeated over three seeds and four training-set sizes, and the model is tested on the external NIH ChestX-ray14 box subset.

## Key findings

| | mAP50 | mAP50-95 |
|---|---|---|
| YOLOv8m, raw multi-reader labels | 0.290 | 0.140 |
| YOLOv8m + WBF-fused labels (baseline) | 0.342 ± 0.004 | 0.167 ± 0.006 |
| + CBAM (r = 16) | 0.348 ± 0.009 | 0.174 ± 0.003 |
| + SimAM | 0.348 ± 0.005 | 0.173 ± 0.003 |
| **+ three-stage training (optimized)** | **0.360 ± 0.003** | **0.175 ± 0.002** |

Mean ± SD over seeds 42, 123 and 3407 on the 90/10 validation split. The raw-label row is a single run (seed 42) trained and evaluated on the raw multi-radiologist labels; all other rows use WBF-fused labels for training and validation. The validation set was also used for checkpoint selection, so these are validation estimates; on a separate 80/10/10 hold-out split the test mAP50 was 0.333–0.354 (single runs).

- **Label fusion:** training on WBF-fused labels raised mAP50 from 0.290 to 0.342 (evaluated against fused labels) with a standard detector and an unmodified loss; fusion reduced the annotations from 36,096 to 22,240 boxes. The fused boxes are a consistent consensus of the readers, not a more accurate localization, and consolidating multi-radiologist annotations is not claimed as novel.
- **Attention modules showed no consistent gain** under limited data: CBAM and SimAM improved mAP50 by +0.007 on average, the gains were not consistent across seeds (confidence intervals include zero), and neither helped with 25% of the training data.
- **The three-stage training recipe** gave +0.018 mAP50 (present in all three seeds), the only improvement that clearly exceeded training variability; its mAP50-95 gain (+0.008) did not. The best single run (seed 42) reached 0.364 mAP50. The recipe also changes the learning-rate schedule, augmentation and epoch budget, which were not separated in the ablation.
- **Contrast preprocessing** (aggressive and hybrid multi-channel inputs) showed no reliable benefit; differences were of the order of the seed-to-seed variability.
- **Substantial domain shift:** on the NIH ChestX-ray14 box subset (six shared classes, never used for training or model selection) the model reached 0.069 mAP50 and 0.020 mAP50-95.

![Training-data ratio vs. mAP](docs/data_ratio.png)

*Effect of the training-set size (nested, class-stratified subsets; single runs, seed 42).*

## Repository layout

```
cxr/                     package: class names, CBAM / SimAM blocks, model builder
configs/
  vindr.yaml             dataset config (14 classes, 90/10 split)
  models/                YOLOv8m + CBAM / SimAM architecture files
scripts/data/
  01_wbf_fusion.py       fuse the 3 radiologists' boxes with WBF (IoU 0.35)
  02_build_yolo_dataset.py  YOLO labels + 90/10 (or 80/10/10) split, seed 42
  03_rgb_variants.py     aggressive / hybrid multi-channel inputs
  04_make_subsets.py     nested class-stratified 25/50/75/100% training subsets
  05_prepare_nih.py      NIH ChestX-ray14 box subset -> YOLO test set
scripts/analysis/
  localization_rate.py   IoU-threshold localization rate (Tables 6, 9)
  reader_agreement.py    inter-reader agreement (Table 15)
  failure_cases.py       GT vs prediction panels
  plot_data_ratio.py     data-size figure
train.py                 single-stage and three-stage training
evaluate.py              P / R / F1 / AP50 / AP75 / mAP50-95, overall and per class
archive/                 all original notebooks and scripts written during the project (see archive/README.md)
```

## Setup

```bash
pip install -r requirements.txt
```

Experiments were run with Ultralytics 8.4.49 and PyTorch 2.10 on NVIDIA A100 GPUs. CBAM and SimAM are registered with Ultralytics at import time (`cxr/attention.py`), so the installed package is not modified.

## Data

The datasets are not redistributed here. Download them from their sources:

- VinDr-CXR: https://physionet.org/content/vindr-cxr/1.0.0/ (credentialed access)
- NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC (`BBox_List_2017.csv` and the image folders)

```bash
# images: convert the box-annotated VinDr-CXR DICOMs to 8-bit JPEG at the original resolution
# (RescaleSlope / RescaleIntercept applied), named <image_id>.jpg, in data/images_jpg
# 1. fuse the radiologists' boxes
python scripts/data/01_wbf_fusion.py --csv vindr/annotations/train.csv --out data/train_wbf.csv
# 2. YOLO dataset, 90/10 split (3,955 / 439 images); add --holdout for 80/10/10
python scripts/data/02_build_yolo_dataset.py --csv data/train_wbf.csv --images data/images_jpg --out data/vindr_yolo
# optional: data-size subsets, RGB variants, NIH test set
python scripts/data/04_make_subsets.py --dataset data/vindr_yolo
python scripts/data/03_rgb_variants.py --src data/vindr_yolo --out data/vindr_yolo_hybrid --variant hybrid
python scripts/data/05_prepare_nih.py --nih-root /path/to/NIH-ChestXRay --out data/nih_yolo
```

## Training

```bash
python train.py --model baseline  --seed 42     # single stage, 90 epochs
python train.py --model cbam      --seed 42     # CBAM after the P3/P4/P5 backbone C2f blocks
python train.py --model simam     --seed 42     # SimAM at the P3/P4 head features
python train.py --model optimized --seed 42     # three-stage recipe
python train.py --model baseline --subset data/vindr_yolo/subsets/train_25.txt   # data-size study
```

| Stage | Epochs (max) | Frozen | lr0 → lrf | Augmentation (rot / transl / scale / shear / erasing) | Patience |
|---|---|---|---|---|---|
| 1 warm-up | 20 | first 10 layers | 0.001 → 0.1 | ±3° / 3% / 0.2 / 0 / 0.2 | 10 |
| 2 full training | 100 | – | 0.0005 → 0.005 | ±12° / 12% / 0.6 / 3° / 0.5 | 30 |
| 3 refinement | 80 | – | 0.00008 → 0.01 | ±5° / 5% / 0.25 / 0 / 0.15 | 25 |

All stages use AdamW, cosine LR, dropout 0.3, weight decay 0.001, RandAugment, batch 16, 640 × 640 inputs, and no HSV, vertical-flip or mosaic augmentation.

## Evaluation

```bash
python evaluate.py --weights runs/optimized_s42/stage3/weights/best.pt --data configs/vindr.yaml
python evaluate.py --weights runs/optimized_s42/stage3/weights/best.pt --data data/nih_yolo/data.yaml --out results/nih
python scripts/analysis/localization_rate.py --weights <best.pt> --images data/vindr_yolo/images/val --labels data/vindr_yolo/labels/val
python scripts/analysis/reader_agreement.py --csv vindr/annotations/train.csv
```

## Original experiment code

The cleaned code above was rewritten from the notebooks and scripts used during the project. All of those originals, including earlier and intermediate experiments, are kept in [`archive/`](archive/README.md); `archive/colab/08_final_protocol_ultralytics_8_4_49.ipynb` is the notebook of the final protocol.

## Citation

```bibtex
@article{sogut_cxr_limited_data,
  title   = {A Systematic Evaluation of Attention Mechanisms, Label Fusion, and Preprocessing Strategies for Chest X-ray Object Detection Under Limited Data},
  author  = {S{\"o}{\u{g}}{\"u}t, Ahmet and Yal{\i}{\c{c}}, Hamdi Yal{\i}n and U{\c{c}}an, Alaettin and D{\"o}rterler, Murat},
  journal = {Journal of X-Ray Science and Technology},
  year    = {2026},
  doi     = {10.1177/08953996261516161},
  note    = {In press}
}
```

## License

Code: MIT (see `LICENSE`). VinDr-CXR and NIH ChestX-ray14 are subject to their own licenses and terms of use.
