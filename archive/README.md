# Archive: original experiment code

Everything here is the code as it was written during the project (Colab notebooks and local
scripts), kept for transparency. Comments are mostly in Turkish, paths point to the original
Google Drive / Windows folders, and some scripts are earlier versions of each other.
Notebook outputs were removed and files were renamed to descriptive ASCII names; the code
itself is unchanged. **For reproducing the paper, use the cleaned code in the repository root.**

## Colab notebooks (`colab/`)

| Notebook | Content |
|---|---|
| `01_thesis_nih_classification.ipynb` | Earlier graduation-project work: multi-label classification on NIH ChestX-ray14 |
| `02_cbam_v1_local.ipynb`, `03_cbam_v1_colab_main_training.ipynb` | First submission: baseline, first CBAM version, staged training, raw-label preparation |
| `04_revision_seeds_raw_labels.ipynb` | Start of the revision: seeds 42 / 123 / 3407, "before WBF" raw-label baseline, CBAM |
| `05_data_fraction_experiments.ipynb` | Revision, run in parallel with 06-07: training-data-size study, CBAM / SimAM runs, seeds |
| `06_cbam_simam_80_10_10.ipynb` | Revision: CBAM / SimAM on the 80/10/10 hold-out split |
| `07_cbam_simam_fraction.ipynb` | Revision: CBAM / SimAM on data fractions |
| `08_final_protocol_ultralytics_8_4_49.ipynb` | **Last version.** All models re-run with Ultralytics 8.4.49 (same version for SimAM and CBAM): standard and minimal CBAM, SimAM, seeds, stratified subsets, 80/10/10 hold-out |

### How the data-size subsets evolved

1. First runs used Ultralytics' `fraction` training argument. It takes the first N% of the
   training list in order, so the class distribution of the subsets was not controlled.
2. These were replaced by a class-stratified split script (multilabel iterative
   stratification + greedy correction, seed 42; "Yeni Shuffle" cell of notebook 08). It wrote
   nested lists `train_100/75/50/25.txt` (3,955 / 2,966 / 1,978 / 989 images), which were copied
   to Google Drive (`VinDR/StratFrac/`) and used for all data-size results in the paper.
   The cleaned version of this script is `scripts/data/04_make_subsets.py` in the repository root.
3. In the latest saved state of notebook 08, `run_baseline(pct)` / `run_optimized(pct)` point
   to the full `data.yaml` (the cell was edited later for the 100% seed runs). The data-size runs
   themselves were trained with `make_yaml(pct)`, i.e. the stratified lists, as the training log
   of the revision shows.

## Local scripts (`scripts/`)

| Folder | Files |
|---|---|
| `data_prep/` | WBF fusion (`wbf_fusion.py`, IoU 0.35), YOLO split (`build_yolo_dataset_split.py`), aggressive / hybrid RGB inputs, WBF on YOLO labels, reader support and pairwise IoU, class counts |
| `visualization/` | raw vs. WBF boxes, hybrid RGB preview, random samples |
| `training/` | first baseline and CBAM training scripts, first CBAM model YAML |
| `evaluation/` | COCO-style evaluation (pycocotools), YOLO -> COCO ground truth |
| `nih_cross_dataset/` | NIH box subset to YOLO, label mapping, mAP and IoU-threshold localization |
| `failure_analysis/` | three versions of the failure-case visualizer |
| `figures/` | first data-ratio figure (values from an earlier run, not the final Table 13) |
| `demo_app/` | Streamlit / HTML demo for browsing model predictions |
