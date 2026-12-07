import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ── Ayarlar ──────────────────────────────────────────────────────────────────
MODEL_PATH  = "best.pt"
IMAGES_DIR  = "val/images/val"
LABELS_DIR  = "val/labels/val"
SAVE_DIR    = "failure"
CONF        = 0.25
IOU_THRESH  = 0.5

# ── Kurulum ───────────────────────────────────────────────────────────────────
Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names

# Renkler (BGR)
COLOR_GT = (0, 200, 0)       # yeşil  → GT
COLOR_TP = (255, 200, 0)     # cyan   → TP (doğru tahmin)
COLOR_FP = (0, 0, 220)       # kırmızı→ FP (yanlış tahmin)
COLOR_FN = (0, 165, 255)     # turuncu→ FN (kaçırılan)

# ── Yardımcı ─────────────────────────────────────────────────────────────────
def iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter  = max(0, xB - xA) * max(0, yB - yA)
    areaA  = (a[2]-a[0]) * (a[3]-a[1])
    areaB  = (b[2]-b[0]) * (b[3]-b[1])
    union  = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

def yolo_to_xyxy(cx, cy, w, h, W, H):
    return [(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H]

def draw_box(img, box, color, label):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness  = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    # Etiket kutusu — görüntü dışına taşmasın
    label_y = y1 - th - 8 if y1 - th - 8 > 0 else y2 + th + 8
    cv2.rectangle(img,
                  (x1, label_y - 2),
                  (x1 + tw + 6, label_y + th + 4),
                  color, -1)
    cv2.putText(img, label,
                (x1 + 3, label_y + th),
                font, font_scale, (255, 255, 255), thickness)

def add_legend(img):
    items = [
        ("GT  (ground truth)",   COLOR_GT),
        ("TP  (dogru tahmin)",   COLOR_TP),
        ("FP  (yanlis tahmin)",  COLOR_FP),
        ("FN  (kacirilan)",      COLOR_FN),
    ]
    x, y = 10, 10
    for label, color in items:
        cv2.rectangle(img, (x, y), (x + 18, y + 18), color, -1)
        cv2.putText(img, label, (x + 24, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, label, (x + 24, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        y += 26

# ── Görüntü işle ─────────────────────────────────────────────────────────────
def process(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None
    H, W = img.shape[:2]

    # GT oku
    label_path = Path(LABELS_DIR) / (img_path.stem + ".txt")
    gt_boxes = []
    if label_path.exists():
        for line in open(label_path):
            parts = line.strip().split()
            if len(parts) < 5: continue
            gt_boxes.append({
                "cls": int(parts[0]),
                "box": yolo_to_xyxy(*map(float, parts[1:5]), W, H)
            })

    # Model tahmini
    results = model(img_path, conf=CONF, verbose=False)[0]
    pred_boxes = []
    if results.boxes is not None:
        for b in results.boxes:
            pred_boxes.append({
                "cls":  int(b.cls.item()),
                "conf": float(b.conf.item()),
                "box":  b.xyxy[0].tolist()
            })

    # Eşleştir → TP / FP / FN
    matched_gt = set()
    tp_list, fp_list, fn_list = [], [], []

    for pred in pred_boxes:
        best_iou, best_idx = 0.0, -1
        for gi, gt in enumerate(gt_boxes):
            if gt["cls"] != pred["cls"]: continue
            s = iou(pred["box"], gt["box"])
            if s > best_iou:
                best_iou, best_idx = s, gi
        if best_iou >= IOU_THRESH and best_idx not in matched_gt:
            matched_gt.add(best_idx)
            tp_list.append(pred)
        else:
            fp_list.append(pred)

    for gi, gt in enumerate(gt_boxes):
        if gi not in matched_gt:
            fn_list.append(gt)

    # Hiç hata yoksa None döndür (sadece TP varsa gösterme)
    if not fp_list and not fn_list:
        return None, None

    vis = img.copy()

    # GT kutularını çiz
    for gt in gt_boxes:
        draw_box(vis, gt["box"], COLOR_GT, f"GT: {CLASS_NAMES[gt['cls']]}")

    # TP kutularını çiz
    for pred in tp_list:
        draw_box(vis, pred["box"], COLOR_TP,
                 f"TP: {CLASS_NAMES[pred['cls']]} {pred['conf']:.2f}")

    # FP kutularını çiz
    for pred in fp_list:
        draw_box(vis, pred["box"], COLOR_FP,
                 f"FP: {CLASS_NAMES[pred['cls']]} {pred['conf']:.2f}")

    # FN kutularını çiz
    for gt in fn_list:
        draw_box(vis, gt["box"], COLOR_FN, f"FN: {CLASS_NAMES[gt['cls']]}")

    add_legend(vis)

    info = (f"{img_path.name}  |  "
            f"TP: {len(tp_list)}  FP: {len(fp_list)}  FN: {len(fn_list)}")
    return vis, info

# ── Viewer ───────────────────────────────────────────────────────────────────
image_paths = sorted(Path(IMAGES_DIR).glob("*.[jp][pn][g]*"))
print(f"Toplam görüntü: {len(image_paths)}")
print("S=kaydet  →/D=ileri  ←/A=geri  Q=çıkış")

processed = {}
saved_count = 0
cur = 0

def get_frame(i, direction=1):
    """Failure case olan bir sonraki/önceki frame'i bul."""
    while 0 <= i < len(image_paths):
        p = image_paths[i]
        if p not in processed:
            vis, info = process(p)
            processed[p] = (vis, info)
        vis, info = processed[p]
        if vis is not None:
            return vis, info, i
        i += direction
    return None, None, i

while True:
    vis, info, cur = get_frame(cur)

    if vis is None:
        print("Tüm görüntüler gezildi.")
        break

    h, w = vis.shape[:2]
    max_w = 1400
    vis_show = cv2.resize(vis, (max_w, int(h * max_w / w))) if w > max_w else vis

    win = f"[{cur+1}/{len(image_paths)}] {info}  |  S=kaydet  D=ileri  A=geri  Q=cikis"
    cv2.imshow("Failure Cases", vis_show)
    cv2.setWindowTitle("Failure Cases", win)

    key = cv2.waitKey(0) & 0xFF

    if key in (ord('q'), ord('Q'), 27):
        break
    elif key in (ord('s'), ord('S')):
        save_path = f"{SAVE_DIR}/{image_paths[cur].stem}_annotated.jpg"
        cv2.imwrite(save_path, vis)
        saved_count += 1
        print(f"✓ Kaydedildi ({saved_count}): {save_path}")
        cur += 1
    elif key in (ord('d'), ord('D'), 83):   # → ileri
        cur += 1
    elif key in (ord('a'), ord('A'), 81):   # ← geri
        cur = max(0, cur - 1)
        vis, info, cur = get_frame(cur, direction=-1)
        continue

cv2.destroyAllWindows()
print(f"\nToplam {saved_count} görsel kaydedildi → {SAVE_DIR}/")