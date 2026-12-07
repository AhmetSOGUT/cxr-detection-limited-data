"""Model construction: YOLOv8m baseline and attention variants with COCO weight transfer."""

from pathlib import Path

import cxr.attention  # noqa: F401  (registers SimAM / CBAMBlock)
from ultralytics import YOLO

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "models"

MODEL_YAMLS = {
    "cbam": CONFIG_DIR / "yolov8m-cbam.yaml",          # standard CBAM, r = 16 (paper)
    "cbam_min": CONFIG_DIR / "yolov8m-cbam-min.yaml",  # one-unit bottleneck variant
    "simam": CONFIG_DIR / "yolov8m-simam-p34.yaml",
}

# Layer index in yolov8m.pt -> layer index in the modified architecture.
_CBAM_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 7, 7: 9, 8: 10, 9: 12, 10: 13, 11: 14,
             12: 15, 13: 16, 14: 17, 15: 18, 16: 19, 17: 20, 18: 21, 19: 22, 20: 23, 21: 24, 22: 25}
_SIMAM_MAP = {**{i: i for i in range(16)}, 16: 17, 17: 18, 18: 19, 19: 21, 20: 22, 21: 23, 22: 24}
LAYER_MAPS = {"cbam": _CBAM_MAP, "cbam_min": _CBAM_MAP, "simam": _SIMAM_MAP}

# Layers that are expected to stay randomly initialised (CBAM blocks; for SimAM the
# Detect head, whose class branch changes from 80 to 14 classes).
EXPECTED_RANDOM = {"cbam": {5, 8, 11, 25}, "cbam_min": {5, 8, 11, 25}, "simam": {24}}


def build_model(kind: str, weights: str = "yolov8m.pt") -> YOLO:
    """Return a YOLO model. ``kind`` is 'baseline', 'cbam', 'cbam_min' or 'simam'.

    For the attention variants the COCO-pretrained YOLOv8m weights are copied layer by
    layer into the modified architecture; layers that only shift index because a block
    was inserted are remapped, so that only the new blocks start from random weights.
    """
    if kind == "baseline":
        return YOLO(weights)
    if kind not in MODEL_YAMLS:
        raise ValueError(f"unknown model kind: {kind}")

    model = YOLO(str(MODEL_YAMLS[kind])).load(weights)
    old = YOLO(weights).model.state_dict()
    new = model.model.state_dict()

    remap = {}
    for k, v in old.items():
        parts = k.split(".")
        if parts[0] == "model" and int(parts[1]) in LAYER_MAPS[kind]:
            parts[1] = str(LAYER_MAPS[kind][int(parts[1])])
            nk = ".".join(parts)
            if nk in new and new[nk].shape == v.shape:
                remap[nk] = v
    new.update(remap)
    model.model.load_state_dict(new)

    random_layers = {int(k.split(".")[1]) for k in new if k not in remap}
    print(f"[{kind}] {len(remap)}/{len(new)} tensors from COCO weights; "
          f"randomly initialised layers: {sorted(random_layers)}")
    if not random_layers <= EXPECTED_RANDOM[kind]:
        raise RuntimeError("Unexpected layers left without pretrained weights; layer map is wrong.")
    return model
