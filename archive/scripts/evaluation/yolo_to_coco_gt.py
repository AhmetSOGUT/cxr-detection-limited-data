import os
import json
from pathlib import Path
from PIL import Image

# ==========================
# 🔴 SENİN ORTAMIN
# ==========================
BASE_PATH = r"C:/Users/Ahmet/Desktop/BMT-360/work/base_vindr"
SPLIT = "val"

IMAGES_DIR = os.path.join(BASE_PATH, "images", SPLIT)
LABELS_DIR = os.path.join(BASE_PATH, "labels", SPLIT)

PRED_JSON = r"C:/Users/Ahmet/Desktop/BMT-360/work/a/runs/detect/val5/predictions.json"
OUT_JSON  = os.path.join(BASE_PATH, "annotations", f"instances_{SPLIT}.json")

NAMES = [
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
    "Pulmonary fibrosis"
]
# ==========================

def yolo_to_coco_bbox(line, img_w, img_h):
    cls, cx, cy, w, h = line.strip().split()
    cls = int(cls)
    cx, cy, w, h = map(float, (cx, cy, w, h))

    bw = w * img_w
    bh = h * img_h
    x = (cx * img_w) - (bw / 2)
    y = (cy * img_h) - (bh / 2)

    return cls, [float(x), float(y), float(bw), float(bh)], float(bw * bh)

def main():
    images_dir = Path(IMAGES_DIR)
    labels_dir = Path(LABELS_DIR)
    out_json = Path(OUT_JSON)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # 🔥 predictions.json oku
    with open(PRED_JSON, "r", encoding="utf-8") as f:
        preds = json.load(f)

    # image_id → dosya adı eşlemesi
    imgid_to_filename = {}
    for p in preds:
        imgid_to_filename[p["image_id"]] = Path(p["file_name"]).name

    # eşsiz image_id'ler
    image_ids = sorted(imgid_to_filename.keys())

    # category_id'ler string/int olabilir → olduğu gibi kullanacağız
    cat_ids = sorted({p["category_id"] for p in preds})

    coco = {
        "info": {},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }

    # categories (id'yi elleme!)
    for cid, name in zip(cat_ids, NAMES):
        coco["categories"].append({
            "id": cid,
            "name": name,
            "supercategory": "object"
        })

    ann_id = 1

    # 🔥 image_id ve file_name bire bir
    for img_id in image_ids:
        filename = imgid_to_filename[img_id]
        img_path = images_dir / filename

        if not img_path.exists():
            raise FileNotFoundError(f"Resim bulunamadı: {img_path}")

        with Image.open(img_path) as im:
            w, h = im.size

        coco["images"].append({
            "id": img_id,           # 🔥 STRING image_id
            "file_name": filename,
            "width": w,
            "height": h
        })

        label_path = labels_dir / f"{Path(filename).stem}.txt"
        if label_path.exists():
            with open(label_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]

            for ln in lines:
                cls, bbox, area = yolo_to_coco_bbox(ln, w, h)
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,                 # 🔥 STRING
                    "category_id": cat_ids[cls],        # 🔥 predictions ile aynı
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0
                })
                ann_id += 1

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    print(f"[OK] HASH-UYUMLU COCO GT yazıldı:")
    print(out_json)
    print(f"Images: {len(coco['images'])} | Annotations: {len(coco['annotations'])}")

if __name__ == "__main__":
    main()
