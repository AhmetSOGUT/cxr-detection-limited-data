"""
Failure Case Analysis - Chest X-ray YOLOv8m
=============================================
Bu script validation setindeki hatalı tahminleri bulup görselleştirir:
  - False Negative (FN): Gerçek lezyon var ama model bulamadı
  - False Positive (FP): Lezyon yok ama model kutu çizdi
  - Wrong Class      : Doğru bölge ama yanlış sınıf etiketi

Kullanım:
    python failure_case_analysis.py \
        --model   runs/train/exp/weights/best.pt \
        --images  dataset/images/val \
        --labels  dataset/labels/val \
        --output  failure_cases/
"""

import argparse
import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ── Renk paleti (GT=yeşil, FP=kırmızı, FN=mavi, WC=turuncu) ──────────────────
COLOR = {
    "gt":    (0,   200,  0),
    "fp":    (0,   0,    220),
    "fn":    (220, 0,    0),
    "wc":    (0,   165,  255),
}

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion",
    "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis"
]

# ── Yardımcı fonksiyonlar ──────────────────────────────────────────────────────

def xywh2xyxy(cx, cy, w, h, W, H):
    """YOLO normalize → piksel koordinatı"""
    x1 = int((cx - w / 2) * W)
    y1 = int((cy - h / 2) * H)
    x2 = int((cx + w / 2) * W)
    y2 = int((cy + h / 2) * H)
    return x1, y1, x2, y2

def iou(a, b):
    """İki [x1,y1,x2,y2] kutusu arasında IoU hesapla"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0

def draw_box(img, box, label, color, alpha=0.25):
    """Yarı saydam dolgu + kenarlık + etiket çizer"""
    x1, y1, x2, y2 = box
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(img, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

def load_gt(label_path, W, H):
    """YOLO label dosyasını oku → [(cls_id, x1,y1,x2,y2)] listesi"""
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((cls, *xywh2xyxy(cx, cy, w, h, W, H)))
    return boxes  # (cls, x1, y1, x2, y2)

def add_legend(img):
    """Sağ alt köşeye renk açıklaması ekle"""
    entries = [
        ("GT (ground truth)", COLOR["gt"]),
        ("False Positive (FP)", COLOR["fp"]),
        ("False Negative (FN)", COLOR["fn"]),
        ("Wrong Class (WC)",    COLOR["wc"]),
    ]
    x0, y0, step = img.shape[1] - 230, img.shape[0] - 100, 22
    cv2.rectangle(img, (x0 - 5, y0 - 15), (img.shape[1] - 5, y0 + step * len(entries)),
                  (30, 30, 30), -1)
    for i, (text, col) in enumerate(entries):
        y = y0 + i * step
        cv2.rectangle(img, (x0, y), (x0 + 14, y + 14), col, -1)
        cv2.putText(img, text, (x0 + 18, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)

# ── Ana analiz fonksiyonu ──────────────────────────────────────────────────────

def analyse(model_path, images_dir, labels_dir, output_dir,
            conf=0.25, iou_thr=0.45, max_save=6):
    """
    Her görüntü için GT vs. Pred karşılaştırması yapar.
    Hata türlerine göre ayrı klasörlere kaydeder.
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)

    for sub in ("false_positive", "false_negative", "wrong_class", "summary"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)

    image_files = sorted(list(images_dir.glob("*.png")) +
                         list(images_dir.glob("*.jpg")) +
                         list(images_dir.glob("*.jpeg")))

    counts = {"fp": 0, "fn": 0, "wc": 0}
    summary_frames = []          # özet figür için

    for img_path in image_files:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]

        # Gri → 3 kanal (grayscale X-ray olsa bile)
        if len(img_bgr.shape) == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

        label_path = labels_dir / (img_path.stem + ".txt")
        gt_boxes   = load_gt(label_path, W, H)   # [(cls, x1,y1,x2,y2)]

        results    = model.predict(img_path, conf=conf, verbose=False)[0]
        pred_boxes = []                           # [(cls, x1,y1,x2,y2, conf)]
        for box in results.boxes:
            cls  = int(box.cls[0])
            cf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            pred_boxes.append((cls, x1, y1, x2, y2, cf))

        # ── Eşleştirme ────────────────────────────────────────────────────────
        matched_gt   = set()
        matched_pred = set()
        wrong_class_pairs = []

        for pi, pb in enumerate(pred_boxes):
            best_iou, best_gi = 0, -1
            for gi, gb in enumerate(gt_boxes):
                v = iou(pb[1:5], gb[1:5])
                if v > best_iou:
                    best_iou, best_gi = v, gi
            if best_iou >= iou_thr:
                matched_pred.add(pi)
                matched_gt.add(best_gi)
                if pb[0] != gt_boxes[best_gi][0]:      # doğru konum, yanlış sınıf
                    wrong_class_pairs.append((pi, best_gi))

        fp_indices = [i for i in range(len(pred_boxes)) if i not in matched_pred]
        fn_indices = [i for i in range(len(gt_boxes))   if i not in matched_gt]

        has_error = fp_indices or fn_indices or wrong_class_pairs
        if not has_error:
            continue

        # ── Görselleştirme ────────────────────────────────────────────────────
        vis = img_bgr.copy()

        # GT kutularını yeşil çiz
        for cls, x1, y1, x2, y2 in gt_boxes:
            name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)
            draw_box(vis, (x1, y1, x2, y2), f"GT:{name}", COLOR["gt"])

        # FP (kırmızı)
        for pi in fp_indices:
            cls, x1, y1, x2, y2, cf = pred_boxes[pi]
            name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)
            draw_box(vis, (x1, y1, x2, y2), f"FP:{name} {cf:.2f}", COLOR["fp"])

        # FN (mavi) – GT kutusunu farklı renkle yeniden çiz
        for gi in fn_indices:
            cls, x1, y1, x2, y2 = gt_boxes[gi]
            name = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)
            draw_box(vis, (x1, y1, x2, y2), f"FN:{name}", COLOR["fn"])

        # Wrong Class (turuncu)
        for pi, gi in wrong_class_pairs:
            cls_p, x1, y1, x2, y2, cf = pred_boxes[pi]
            cls_g = gt_boxes[gi][0]
            pname = CLASS_NAMES[cls_p] if cls_p < len(CLASS_NAMES) else str(cls_p)
            gname = CLASS_NAMES[cls_g] if cls_g < len(CLASS_NAMES) else str(cls_g)
            draw_box(vis, (x1, y1, x2, y2),
                     f"WC: pred={pname} / gt={gname}", COLOR["wc"])

        add_legend(vis)

        # ── Kaydetme ──────────────────────────────────────────────────────────
        stem = img_path.stem

        if fp_indices and counts["fp"] < max_save:
            cv2.imwrite(str(output_dir / "false_positive" / f"{stem}.png"), vis)
            counts["fp"] += 1

        if fn_indices and counts["fn"] < max_save:
            cv2.imwrite(str(output_dir / "false_negative" / f"{stem}.png"), vis)
            counts["fn"] += 1

        if wrong_class_pairs and counts["wc"] < max_save:
            cv2.imwrite(str(output_dir / "wrong_class" / f"{stem}.png"), vis)
            counts["wc"] += 1

        # Özet figür için birkaç örnek topla
        if len(summary_frames) < 6:
            summary_frames.append((vis.copy(), stem,
                                   len(fp_indices), len(fn_indices), len(wrong_class_pairs)))

    # ── Özet grid figürü (makale için) ────────────────────────────────────────
    if summary_frames:
        thumb_w, thumb_h = 640, 512
        cols = 3
        rows = (len(summary_frames) + cols - 1) // cols
        grid = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)

        for idx, (frame, stem, nfp, nfn, nwc) in enumerate(summary_frames):
            r, c = divmod(idx, cols)
            thumb = cv2.resize(frame, (thumb_w, thumb_h))
            caption = f"FP:{nfp}  FN:{nfn}  WC:{nwc}"
            cv2.putText(thumb, caption, (8, thumb_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            grid[r*thumb_h:(r+1)*thumb_h, c*thumb_w:(c+1)*thumb_w] = thumb

        cv2.imwrite(str(output_dir / "summary" / "failure_cases_grid.png"), grid)
        print(f"\n✅  Özet grid kaydedildi → {output_dir}/summary/failure_cases_grid.png")

    print(f"\n📊 Toplam kaydedilen:")
    print(f"   False Positive : {counts['fp']} görüntü")
    print(f"   False Negative : {counts['fn']} görüntü")
    print(f"   Wrong Class    : {counts['wc']} görüntü")
    print(f"\n💡 İpucu: summary/failure_cases_grid.png dosyasını doğrudan makaleye figure olarak ekleyebilirsin.")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Failure Case Analysis – YOLOv8 CXR")
    parser.add_argument("--model",  required=True, help="best.pt yolu")
    parser.add_argument("--images", required=True, help="val images klasörü")
    parser.add_argument("--labels", required=True, help="val labels klasörü")
    parser.add_argument("--output", default="failure_cases", help="çıktı klasörü")
    parser.add_argument("--conf",   type=float, default=0.25, help="confidence eşiği")
    parser.add_argument("--iou",    type=float, default=0.45, help="IoU eşiği (eşleştirme için)")
    parser.add_argument("--max",    type=int,   default=6,    help="her kategori için max görüntü sayısı")
    args = parser.parse_args()

    analyse(args.model, args.images, args.labels, args.output,
            args.conf, args.iou, args.max)