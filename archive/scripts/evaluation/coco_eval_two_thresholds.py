import os, json, glob
import yaml
from PIL import Image
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ==========================
# ✅ SENİN PATH'LER
# ==========================
MODEL_PATH = r"C:\Users\Ahmet\Desktop\ÜNİ\eğitim sonuçları\Best\weights\best.pt"
DATA_YAML  = r"C:\Users\Ahmet\Desktop\BMT-360\work\base_vindr\data.yaml"

# ==========================
# EVAL AYARLARI
# ==========================
IMGSZ = 640
IOU_NMS = 0.5
MAX_DET = 100  # COCO standard (AR metrics maxDet=100)

# 2 MOD: (1) Ultralytics'e yakın mAP, (2) Makaledeki threshold
EVAL_MODES = [
    {"tag": "COCO-mAP-style (conf=0.001)", "conf": 0.001},
    {"tag": "Paper-threshold (conf=0.5)",  "conf": 0.5},
]

# ==========================
def abspath(root, p):
    if p is None:
        return None
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(root, p)) if root else os.path.normpath(p)

def find_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    out = []
    for e in exts:
        out += glob.glob(os.path.join(folder, e))
    return sorted(out)

def yolo_labels_dir_from_images_dir(images_dir):
    # images/val -> labels/val
    # Windows path separator güvenli replace:
    parts = images_dir.replace("\\", "/").split("/")
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return "/".join(parts).replace("/", os.sep)
    # fallback: aynı dizinde labels arama
    return images_dir.replace("images", "labels")

def build_coco_gt(val_img_dir, val_lbl_dir, names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    gt_json = os.path.join(out_dir, "gt.json")

    img_paths = find_images(val_img_dir)
    if not img_paths:
        raise ValueError(f"Val klasöründe görüntü yok: {val_img_dir}")

    images = []
    annotations = []
    categories = [{"id": i + 1, "name": n} for i, n in enumerate(names)]  # ✅ 1-based
    ann_id = 1

    img_id_map = {}
    for img_id, img_path in enumerate(img_paths, start=1):
        fname = os.path.basename(img_path)
        img_id_map[fname] = img_id

        with Image.open(img_path) as im:
            w, h = im.size

        images.append({"id": img_id, "file_name": fname, "width": w, "height": h})

        label_path = os.path.join(val_lbl_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(label_path):
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                cls, xc, yc, bw, bh = map(float, line.split())
                cls = int(cls)

                x = (xc - bw / 2) * w
                y = (yc - bh / 2) * h
                ww = bw * w
                hh = bh * h

                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls + 1,         # ✅ 1-based
                    "bbox": [float(x), float(y), float(ww), float(hh)],
                    "area": float(ww * hh),
                    "iscrowd": 0
                })
                ann_id += 1

    gt = {"images": images, "annotations": annotations, "categories": categories}
    with open(gt_json, "w", encoding="utf-8") as f:
        json.dump(gt, f)

    missing = 0
    for img_path in img_paths:
        fname = os.path.basename(img_path)
        lp = os.path.join(val_lbl_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(lp):
            missing += 1

    print(f"[INFO] val images : {len(images)}")
    print(f"[INFO] gt boxes   : {len(annotations)}")
    print(f"[INFO] missing lbl: {missing}")
    print(f"[INFO] gt.json    : {gt_json}")

    return gt_json, img_paths, img_id_map

def build_coco_preds(model, img_paths, img_id_map, conf, imgsz, iou, max_det, out_dir):
    pred_json = os.path.join(out_dir, f"pred_conf_{str(conf).replace('.','_')}.json")
    preds = []

    for img_path in img_paths:
        fname = os.path.basename(img_path)
        img_id = img_id_map[fname]

        r = model.predict(
            source=img_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False
        )[0]

        if r.boxes is None or len(r.boxes) == 0:
            continue

        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), sc, c in zip(boxes, scores, clss):
            x = float(x1)
            y = float(y1)
            w = float(x2 - x1)
            h = float(y2 - y1)
            preds.append({
                "image_id": img_id,
                "category_id": int(c) + 1,   # ✅ 1-based
                "bbox": [x, y, w, h],
                "score": float(sc)
            })

    with open(pred_json, "w", encoding="utf-8") as f:
        json.dump(preds, f)

    print(f"[INFO] pred boxes (conf={conf}): {len(preds)}")
    print(f"[INFO] pred.json              : {pred_json}")
    return pred_json

def coco_eval(gt_json, pred_json):
    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(pred_json)

    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.maxDets = [1, 10, 100]  # ✅ standard
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    s = ev.stats
    return {
        "mAP":  float(s[0]),
        "AP50": float(s[1]),
        "AP75": float(s[2]),
        "APs":  float(s[3]),
        "APm":  float(s[4]),
        "APl":  float(s[5]),
        "ARs":  float(s[9]),
        "ARm":  float(s[10]),
        "ARl":  float(s[11]),
    }

def main():
    # YAML oku
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    root = data.get("path", "")
    val_rel = data.get("val", None)
    names = data.get("names", None)
    if names is None:
        raise ValueError("YAML içinde 'names' yok.")
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]

    val_img_dir = abspath(root, val_rel)
    if not val_img_dir or not os.path.isdir(val_img_dir):
        raise ValueError(f"Val images klasörü bulunamadı: {val_img_dir}")

    val_lbl_dir = yolo_labels_dir_from_images_dir(val_img_dir)
    if not os.path.isdir(val_lbl_dir):
        raise ValueError(f"Val labels klasörü bulunamadı: {val_lbl_dir}")

    out_dir = os.path.join(os.path.dirname(DATA_YAML), "_eval_table9_val")
    os.makedirs(out_dir, exist_ok=True)

    gt_json, img_paths, img_id_map = build_coco_gt(val_img_dir, val_lbl_dir, names, out_dir)

    model = YOLO(MODEL_PATH)

    print("\n==============================")
    print("✅ COCOeval Table-9 Outputs")
    print("==============================\n")

    for m in EVAL_MODES:
        pred_json = build_coco_preds(model, img_paths, img_id_map, m["conf"], IMGSZ, IOU_NMS, MAX_DET, out_dir)
        res = coco_eval(gt_json, pred_json)

        print(f"\n--- {m['tag']} ---")
        for k, v in res.items():
            print(f"{k}: {v:.3f}")

        print("\nLaTeX satırı:")
        print(f"& {res['mAP']:.3f} & {res['AP50']:.3f} & {res['AP75']:.3f} & "
              f"{res['APs']:.3f} & {res['APm']:.3f} & {res['APl']:.3f} & "
              f"{res['ARs']:.3f} & {res['ARm']:.3f} & {res['ARl']:.3f} \\\\")
        print("")

if __name__ == "__main__":
    main()
