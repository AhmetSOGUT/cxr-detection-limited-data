# -*- coding: utf-8 -*-
"""
COCOeval (Table-9 style) ÇALIŞAN sürüm
- imgsz=640
- NMS iou=0.5
- max_det=300 (hem predict hem COCOeval.maxDets)
- conf=0.001 (COCO mAP için PR eğrisi gerekir)

Fix'ler:
✅ GT ve Pred bbox'larını görüntü sınırına CLIP ediyor (negatif/taşan/w-h<=0 sorunlarını engeller)
✅ category_id 1'den başlar (pycocotools ile daha stabil)
✅ COCOeval default IoUThrs bırakılır (0.50:0.95)
✅ pred boşsa patlamaz, uyarı verir
"""

import os, json, glob
import yaml
from PIL import Image
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ===================== SENİN GİRDİLERİN =====================
MODEL_PATH = r"C:\Users\Ahmet\Desktop\ÜNİ\eğitim sonuçları\Best\weights\best.pt"
DATA_YAML  = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\data.yaml"

# ===================== PAPER-STYLE AYARLAR ===================
IMGSZ   = 640
CONF    = 0.001   # COCO mAP için düşük
IOU_NMS = 0.5     # NMS IoU
MAX_DET = 300

# ===================== HELPERS ===============================
def abspath(root, p):
    if p is None:
        return None
    if os.path.isabs(p):
        return p
    return os.path.normpath(os.path.join(root, p)) if root else os.path.normpath(p)

def clip_xywh(x, y, w, h, W, H):
    """
    x,y,w,h absolute px -> image bounds içine clip
    Geçersizse None döner.
    """
    # x1,y1 inside
    x1 = max(0.0, min(float(x), float(W - 1)))
    y1 = max(0.0, min(float(y), float(H - 1)))

    # x2,y2 inside
    x2 = max(0.0, min(float(x) + float(w), float(W)))
    y2 = max(0.0, min(float(y) + float(h), float(H)))

    ww = x2 - x1
    hh = y2 - y1

    if ww <= 0 or hh <= 0:
        return None
    return [float(x1), float(y1), float(ww), float(hh)]

# ===================== YAML OKU ===============================
with open(DATA_YAML, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

root = data.get("path", "")
val_rel = data.get("val")
names = data.get("names")
if names is None:
    raise ValueError("YAML içinde 'names' bulunamadı.")

# names dict olabilir
if isinstance(names, dict):
    names = [names[i] for i in range(len(names))]

val_img_dir = abspath(root, val_rel)
if val_img_dir is None or not os.path.isdir(val_img_dir):
    raise ValueError(f"val images klasörü bulunamadı: {val_img_dir}")

# labels klasörünü otomatik tahmin et: images/val -> labels/val
val_lbl_dir = val_img_dir.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
if not os.path.isdir(val_lbl_dir):
    raise ValueError(
        "labels/val klasörü bulunamadı.\n"
        f"Tahmin edilen: {val_lbl_dir}\n"
        "Çözüm: dataset yapında labels/val nerede ise bu scriptte 'val_lbl_dir' değişkenini ona göre düzelt."
    )

# ===================== VAL IMAGES LİSTESİ =====================
exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
img_paths = []
for e in exts:
    img_paths += glob.glob(os.path.join(val_img_dir, e))
img_paths = sorted(img_paths)

if not img_paths:
    raise ValueError(f"Val klasöründe görüntü yok: {val_img_dir}")

# ===================== OUTPUT DİZİNİ ==========================
out_dir = os.path.join(os.path.dirname(DATA_YAML), "_paper_eval")
os.makedirs(out_dir, exist_ok=True)
gt_json   = os.path.join(out_dir, "gt.json")
pred_json = os.path.join(out_dir, "pred.json")

# ===================== COCO GT OLUŞTUR ========================
# category_id'leri 1-index yap
categories = [{"id": i + 1, "name": n} for i, n in enumerate(names)]

images = []
annotations = []
img_id_map = {}       # file_name -> img_id
img_wh_map = {}       # img_id -> (W,H)
ann_id = 1

for img_id, img_path in enumerate(img_paths, start=1):
    fname = os.path.basename(img_path)

    with Image.open(img_path) as im:
        W, H = im.size

    images.append({"id": img_id, "file_name": fname, "width": W, "height": H})
    img_id_map[fname] = img_id
    img_wh_map[img_id] = (W, H)

    label_path = os.path.join(val_lbl_dir, os.path.splitext(fname)[0] + ".txt")
    if not os.path.exists(label_path):
        continue

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue

            cls, xc, yc, bw, bh = map(float, parts[:5])
            cls = int(cls)

            # YOLO (xc,yc,bw,bh) normalized -> xywh absolute
            x = (xc - bw / 2) * W
            y = (yc - bh / 2) * H
            ww = bw * W
            hh = bh * H

            bbox = clip_xywh(x, y, ww, hh, W, H)
            if bbox is None:
                continue

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls + 1,
                "bbox": bbox,
                "area": float(bbox[2] * bbox[3]),
                "iscrowd": 0
            })
            ann_id += 1

gt = {"images": images, "annotations": annotations, "categories": categories}
with open(gt_json, "w", encoding="utf-8") as f:
    json.dump(gt, f)

print(f"[INFO] val images : {len(images)}")
print(f"[INFO] gt boxes   : {len(annotations)}")
print(f"[INFO] gt.json    : {gt_json}")

# ===================== PRED ÜRET ===============================
model = YOLO(MODEL_PATH)
preds = []

for img_path in img_paths:
    fname = os.path.basename(img_path)
    img_id = img_id_map[fname]
    W, H = img_wh_map[img_id]

    r = model.predict(
        source=img_path,
        imgsz=IMGSZ,
        conf=CONF,
        iou=IOU_NMS,
        max_det=MAX_DET,
        verbose=False
    )[0]

    if r.boxes is None or len(r.boxes) == 0:
        continue

    boxes_xyxy = r.boxes.xyxy.cpu().numpy()
    scores = r.boxes.conf.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), sc, c in zip(boxes_xyxy, scores, clss):
        x = float(x1)
        y = float(y1)
        w = float(x2 - x1)
        h = float(y2 - y1)

        bbox = clip_xywh(x, y, w, h, W, H)
        if bbox is None:
            continue

        preds.append({
            "image_id": int(img_id),
            "category_id": int(c) + 1,
            "bbox": bbox,
            "score": float(sc)
        })

with open(pred_json, "w", encoding="utf-8") as f:
    json.dump(preds, f)

print(f"[INFO] pred boxes : {len(preds)}")
print(f"[INFO] pred.json  : {pred_json}")

if len(preds) == 0:
    print("\n[WARN] Hiç tahmin yok. CONF çok yüksek olabilir ya da model hiç bulamıyor.")
    print("      CONF'u 0.001 -> 0.0005 gibi daha da düşürmeyi deneyebilirsin.")
    raise SystemExit(0)

# ===================== COCOeval ===============================
coco_gt = COCO(gt_json)
coco_dt = coco_gt.loadRes(pred_json)

e = COCOeval(coco_gt, coco_dt, iouType="bbox")

# max_det=300 ile hizala
e.params.maxDets = [1, 10, 300]

# iouThrs'i elle set etmiyoruz (default: 0.50:0.95)
e.evaluate()
e.accumulate()
e.summarize()

s = e.stats
result = {
    "mAP":  float(s[0]),   # AP 0.50:0.95 (COCO mAP)
    "AP50": float(s[1]),
    "AP75": float(s[2]),
    "APs":  float(s[3]),
    "APm":  float(s[4]),
    "APl":  float(s[5]),
    "ARs":  float(s[9]),
    "ARm":  float(s[10]),
    "ARl":  float(s[11]),
}

print("\n=== FINAL (Table 9 columns) ===")
for k, v in result.items():
    print(f"{k}: {v:.3f}")

print("\nLaTeX satırı (kopyala-yapıştır):")
print(f"& {result['mAP']:.3f} & {result['AP50']:.3f} & {result['AP75']:.3f} & "
      f"{result['APs']:.3f} & {result['APm']:.3f} & {result['APl']:.3f} & "
      f"{result['ARs']:.3f} & {result['ARm']:.3f} & {result['ARl']:.3f} \\\\")
