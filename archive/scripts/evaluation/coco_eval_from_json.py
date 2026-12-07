import json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import pandas as pd

# ==========================
# ✅ PATH'LERİ GÖM
# ==========================
GT_COCO_JSON = r"C:/Users/Ahmet/Desktop/BMT-360/work/base_vindr/annotations/instances_val.json"
PRED_JSON    = r"C:/Users/Ahmet/Desktop/BMT-360/work/a/runs/detect/val7/predictions.json"

# Table 9 satır bilgileri (kendine göre düzenle)
STUDY   = "Ours (This work)"
SPLIT   = "VinDr-CXR-70/30"   # sende 90/10 ise değiştir
MODEL   = "YOLOv8 (Proposed)"
OUT_CSV = "table9_like.csv"
# ==========================


def main():
    gt_path = Path(GT_COCO_JSON)
    dt_path = Path(PRED_JSON)

    assert gt_path.exists(), f"GT_COCO_JSON bulunamadı: {gt_path}"
    assert dt_path.exists(), f"PRED_JSON bulunamadı: {dt_path}"

    coco_gt = COCO(str(gt_path))

    with open(dt_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    # COCOeval: detections list boş olmasın
    assert isinstance(preds, list) and len(preds) > 0, "predictions.json boş veya format yanlış."

    coco_dt = coco_gt.loadRes(str(dt_path))

    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")

    # Makaledeki gibi: maxDets=100 (COCO default zaten [1,10,100], stats maxDets=100 kullanır)
    ev.params.maxDets = [1, 10, 300]

    # Evaluate
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    # COCOeval stats sırası:
    # 0: AP (0.50:0.95) all
    # 1: AP50
    # 2: AP75
    # 3: AP small
    # 4: AP medium
    # 5: AP large
    # 6: AR@1
    # 7: AR@10
    # 8: AR@100
    # 9: AR small
    # 10: AR medium
    # 11: AR large
    s = ev.stats

    row = {
        "Study": STUDY,
        "Training/Validation": SPLIT,
        "Model": MODEL,
        "mAP":  round(float(s[0]), 3),
        "AP50": round(float(s[1]), 3),
        "AP75": round(float(s[2]), 3),
        "APs":  round(float(s[3]), 3),
        "APm":  round(float(s[4]), 3),
        "APl":  round(float(s[5]), 3),
        "ARs":  round(float(s[9]), 3),
        "ARm":  round(float(s[10]), 3),
        "ARl":  round(float(s[11]), 3),
    }

    df = pd.DataFrame([row])
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print("\n=== TABLE-9 LIKE (COCOeval) ===")
    print(df.to_string(index=False))
    print(f"\n[OK] CSV yazıldı: {OUT_CSV}")


if __name__ == "__main__":
    main()
