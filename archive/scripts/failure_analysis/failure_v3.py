"""
Failure Case Visualizer — Chest X-ray YOLOv8
=============================================
Kullanım:
    python failure_case_viz.py

Çıktı:
    failure_cases/  klasörü altında her görüntü için yan yana
    (GT | Prediction) karşılaştırma görseli kaydedilir.
"""

import os, random
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# ─── AYARLAR ────────────────────────────────────────────────────────────────
MODEL_PATH  = "best.pt"
IMAGES_DIR  = "val/images/val"
LABELS_DIR  = "val/labels/val"
OUTPUT_DIR  = "failure_cases"
CONF_THRESH = 0.25   # tahmin eşiği
IOU_THRESH  = 0.5    # GT ile eşleşme için IoU eşiği
N_SAMPLES   = 12     # kaç görüntü çıkarılsın (rastgele seçim)
SEED        = 42

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion",
    "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis"
]

# Her sınıf için sabit renk (BGR)
COLORS = [
    (255,100,100),(100,255,180),(255,200,50),(50,200,255),
    (200,100,255),(100,255,100),(255,150,50),(50,150,255),
    (255,50,200),(150,255,50),(50,255,255),(255,255,50),
    (200,50,255),(100,200,150)
]

# ─── YARDIMCI FONKSİYONLAR ───────────────────────────────────────────────────

def xywhn_to_xyxy(box, W, H):
    cx, cy, w, h = box
    x1 = int((cx - w/2) * W)
    y1 = int((cy - h/2) * H)
    x2 = int((cx + w/2) * W)
    y2 = int((cy + h/2) * H)
    return x1, y1, x2, y2

def iou(a, b):
    """İki [x1,y1,x2,y2] kutu için IoU hesapla."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def draw_box(img, x1, y1, x2, y2, color, label, alpha=0.15):
    """Yarı saydam dolgu + kenarlık + etiket çizer."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1,y1), (x2,y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
    # Etiket arka planı
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ty = max(y1-4, th+4)
    cv2.rectangle(img, (x1, ty-th-4), (x1+tw+6, ty+2), color, -1)
    cv2.putText(img, label, (x1+3, ty-2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)

def classify_detection(pred_box, pred_cls, gt_boxes, gt_classes):
    """
    Bir tahmini sınıflandır:
      TP  → doğru sınıf + IoU >= eşik
      FP_wrong_class → kutu örtüşüyor ama sınıf yanlış
      FP  → hiçbir GT ile örtüşmüyor (hayalet tespit)
    """
    best_iou, best_gt_cls = 0.0, None
    for gb, gc in zip(gt_boxes, gt_classes):
        v = iou(pred_box, gb)
        if v > best_iou:
            best_iou, best_gt_cls = v, gc
    if best_iou >= IOU_THRESH:
        if pred_cls == best_gt_cls:
            return "TP"
        else:
            return "FP_wrong_class"
    return "FP"

def find_fn(pred_boxes, pred_classes, gt_boxes, gt_classes):
    """GT kutularından hangileri hiçbir tahminle eşleşmedi (FN)?"""
    fn_indices = []
    for i, (gb, gc) in enumerate(zip(gt_boxes, gt_classes)):
        matched = False
        for pb, pc in zip(pred_boxes, pred_classes):
            if iou(pb, gb) >= IOU_THRESH and pc == gc:
                matched = True; break
        if not matched:
            fn_indices.append(i)
    return fn_indices

# ─── ANA FONKSİYON ───────────────────────────────────────────────────────────

def visualize_failures():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = YOLO(MODEL_PATH)

    img_paths = sorted(Path(IMAGES_DIR).glob("*.png"))
    img_paths += sorted(Path(IMAGES_DIR).glob("*.jpg"))
    random.seed(SEED)
    random.shuffle(img_paths)

    saved = 0
    stats = {"TP": 0, "FP": 0, "FP_wrong_class": 0, "FN": 0}

    for img_path in img_paths:
        if saved >= N_SAMPLES:
            break

        label_path = Path(LABELS_DIR) / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        img_orig = cv2.imread(str(img_path))
        if img_orig is None:
            continue
        H, W = img_orig.shape[:2]

        # ── GT yükle ──
        gt_boxes, gt_classes = [], []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5: continue
                cls_id = int(parts[0])
                box = list(map(float, parts[1:5]))
                gt_boxes.append(xywhn_to_xyxy(box, W, H))
                gt_classes.append(cls_id)

        # ── Tahmin ──
        results = model(img_path, conf=CONF_THRESH, verbose=False)[0]
        pred_boxes, pred_classes, pred_confs = [], [], []
        for box in results.boxes:
            cls_id = int(box.cls.item())
            conf   = float(box.conf.item())
            xyxy   = list(map(int, box.xyxy[0].tolist()))
            pred_boxes.append(xyxy)
            pred_classes.append(cls_id)
            pred_confs.append(conf)

        # ── Hata tipleri ──
        fp_count = 0; wrong_cls_count = 0
        for pb, pc in zip(pred_boxes, pred_classes):
            tag = classify_detection(pb, pc, gt_boxes, gt_classes)
            stats[tag] += 1
            if tag == "FP": fp_count += 1
            if tag == "FP_wrong_class": wrong_cls_count += 1

        fn_idxs = find_fn(pred_boxes, pred_classes, gt_boxes, gt_classes)
        stats["FN"] += len(fn_idxs)

        # Sadece hatası olan görselleri kaydet
        has_error = fp_count > 0 or wrong_cls_count > 0 or len(fn_idxs) > 0
        if not has_error:
            continue

        # ── GT panel ──
        gt_img = img_orig.copy()
        for i, (gb, gc) in enumerate(zip(gt_boxes, gt_classes)):
            color = COLORS[gc % len(COLORS)]
            is_fn = i in fn_idxs
            lbl = CLASS_NAMES[gc] + (" [MISSED]" if is_fn else "")
            draw_box(gt_img, *gb, color, lbl)

        # ── Pred panel ──
        pred_img = img_orig.copy()
        for pb, pc, conf in zip(pred_boxes, pred_classes, pred_confs):
            tag = classify_detection(pb, pc, gt_boxes, gt_classes)
            color = COLORS[pc % len(COLORS)]
            if tag == "FP":
                marker = " [FP]"
                color = (0, 0, 220)        # kırmızı — yanlış alarm
            elif tag == "FP_wrong_class":
                marker = " [WRONG CLS]"
                color = (0, 140, 255)      # turuncu — yanlış sınıf
            else:
                marker = ""
            lbl = f"{CLASS_NAMES[pc]}{marker} {conf:.2f}"
            draw_box(pred_img, *pb, color, lbl)

        # ── Başlıklar ──
        pad = 32
        def add_title(img, text):
            out = np.zeros((pad, img.shape[1], 3), dtype=np.uint8) + 30
            cv2.putText(out, text, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220,220,220), 1, cv2.LINE_AA)
            return np.vstack([out, img])

        gt_img   = add_title(gt_img,   "Ground Truth")
        pred_img = add_title(pred_img, f"Prediction  |  FP:{fp_count}  WrongCls:{wrong_cls_count}  FN:{len(fn_idxs)}")

        # ── Yan yana birleştir ──
        divider = np.ones((gt_img.shape[0], 4, 3), dtype=np.uint8) * 80
        combined = np.hstack([gt_img, divider, pred_img])

        out_path = os.path.join(OUTPUT_DIR, f"failure_{saved+1:02d}_{img_path.stem}.png")
        cv2.imwrite(out_path, combined)
        print(f"[{saved+1:02d}] Kaydedildi → {out_path}  "
              f"(FP:{fp_count}  WrongCls:{wrong_cls_count}  FN:{len(fn_idxs)})")
        saved += 1

    # ── Özet istatistik ──
    print("\n" + "="*50)
    print("ÖZET İSTATİSTİK")
    print("="*50)
    total_pred = stats["TP"] + stats["FP"] + stats["FP_wrong_class"]
    print(f"  Toplam tahmin : {total_pred}")
    print(f"  TP            : {stats['TP']}")
    print(f"  FP (hayalet)  : {stats['FP']}")
    print(f"  FP (yanlış cls): {stats['FP_wrong_class']}")
    print(f"  FN (kaçırılan): {stats['FN']}")
    if total_pred:
        print(f"  Precision     : {stats['TP']/total_pred:.3f}")
    print(f"\n  Görseller → ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    visualize_failures()