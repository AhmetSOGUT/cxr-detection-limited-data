import os
import glob
from pathlib import Path

from ensemble_boxes import weighted_boxes_fusion

# =========================
# AYARLAR
# =========================
IMG_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\images\val"        # .jpg/.png
LBL_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\labels\val"        # YOLO .txt
OUT_LBL_DIR = r"C:\Users\Ahmet\Desktop\BMT-360\work\a"

# WBF parametreleri
IOU_THR = 0.55          # üst üste binme eşiği (0.5-0.7 arası sık kullanılır)
SKIP_BOX_THR = 0.0      # score filtresi (GT için 0.0 kalabilir)
MERGE_ONLY_SAME_CLASS = True  # sınıf bazında birleştir
KEEP_SINGLE = True      # tek kalan kutuları aynen tut

# =========================
# YOLO <-> XYXY DÖNÜŞÜMLERİ
# =========================
def yolo_to_xyxy(box):
    # box: (cx, cy, w, h) normalized [0..1]
    cx, cy, w, h = box
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return [x1, y1, x2, y2]

def xyxy_to_yolo(box):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return [cx, cy, w, h]

def clamp01(v):
    return max(0.0, min(1.0, v))

def clamp_box_xyxy(b):
    x1, y1, x2, y2 = b
    x1 = clamp01(x1); y1 = clamp01(y1)
    x2 = clamp01(x2); y2 = clamp01(y2)
    # olası terslikleri düzelt
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return [x1, y1, x2, y2]

# =========================
# LABEL OKU/YAZ
# =========================
def read_yolo_label(txt_path):
    """
    returns:
      classes: list[int]
      boxes_yolo: list[[cx,cy,w,h]]
    """
    classes = []
    boxes = []
    if not os.path.exists(txt_path):
        return classes, boxes

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            classes.append(cls)
            boxes.append([cx, cy, w, h])
    return classes, boxes

def write_yolo_label(txt_path, classes, boxes_yolo):
    Path(os.path.dirname(txt_path)).mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        for cls, (cx, cy, w, h) in zip(classes, boxes_yolo):
            # 6 basamak genelde yeterli
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

# =========================
# WBF UYGULA
# =========================
def wbf_clean(classes, boxes_yolo, iou_thr=0.55, skip_box_thr=0.0):
    if len(boxes_yolo) == 0:
        return [], []

    # xyxy normalize
    boxes_xyxy = [clamp_box_xyxy(yolo_to_xyxy(b)) for b in boxes_yolo]
    scores = [1.0] * len(boxes_xyxy)  # GT -> 1.0

    if MERGE_ONLY_SAME_CLASS:
        # sınıf sınıf uygula
        out_classes = []
        out_boxes_yolo = []

        uniq_classes = sorted(set(classes))
        for c in uniq_classes:
            idxs = [i for i, cls in enumerate(classes) if cls == c]
            if len(idxs) == 1 and KEEP_SINGLE:
                b = boxes_xyxy[idxs[0]]
                out_classes.append(c)
                out_boxes_yolo.append(xyxy_to_yolo(b))
                continue
            if len(idxs) == 0:
                continue

            b_list = [[boxes_xyxy[i] for i in idxs]]
            s_list = [[scores[i] for i in idxs]]
            l_list = [[c for _ in idxs]]

            fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
                b_list, s_list, l_list,
                iou_thr=iou_thr,
                skip_box_thr=skip_box_thr
            )

            for fb, fl in zip(fused_boxes, fused_labels):
                fb = clamp_box_xyxy(fb)
                out_classes.append(int(fl))
                out_boxes_yolo.append(xyxy_to_yolo(fb))

        return out_classes, out_boxes_yolo

    else:
        # tüm sınıfları birlikte fuse et (genelde önerilmez)
        b_list = [boxes_xyxy]
        s_list = [scores]
        l_list = [classes]

        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
            b_list, s_list, l_list,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr
        )

        out_classes = [int(x) for x in fused_labels]
        out_boxes_yolo = [xyxy_to_yolo(clamp_box_xyxy(b)) for b in fused_boxes]
        return out_classes, out_boxes_yolo

# =========================
# TOPLU İŞLE
# =========================
def main():
    Path(OUT_LBL_DIR).mkdir(parents=True, exist_ok=True)

    img_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    img_paths = []
    for ext in img_exts:
        img_paths.extend(glob.glob(os.path.join(IMG_DIR, ext)))

    if not img_paths:
        print("❌ Görsel bulunamadı. IMG_DIR doğru mu?")
        return

    done = 0
    for img_path in img_paths:
        stem = Path(img_path).stem
        in_lbl = os.path.join(LBL_DIR, stem + ".txt")
        out_lbl = os.path.join(OUT_LBL_DIR, stem + ".txt")

        classes, boxes_yolo = read_yolo_label(in_lbl)
        if len(boxes_yolo) == 0:
            # etiketi yoksa boş dosya üretmek istersen aç
            # write_yolo_label(out_lbl, [], [])
            continue

        new_classes, new_boxes = wbf_clean(classes, boxes_yolo, IOU_THR, SKIP_BOX_THR)
        write_yolo_label(out_lbl, new_classes, new_boxes)

        done += 1

    print(f"✅ Bitti. İşlenen label sayısı: {done}")
    print(f"📁 Yeni label klasörü: {OUT_LBL_DIR}")

if __name__ == "__main__":
    main()
