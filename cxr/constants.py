"""Shared constants."""

# VinDr-CXR local labels, in the order of the dataset's class_id column ("No finding" = 14 is dropped).
CLASS_NAMES = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Consolidation",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Nodule/Mass",
    "Other lesion",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
]
NUM_CLASSES = len(CLASS_NAMES)

# Seeds used for the multi-seed experiments in the paper.
SEEDS = (42, 123, 3407)

# Weighted Boxes Fusion settings used for the multi-radiologist labels.
WBF_IOU_THR = 0.35
WBF_SKIP_BOX_THR = 0.0001
