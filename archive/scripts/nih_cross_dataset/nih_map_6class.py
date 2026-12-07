import os, shutil
import numpy as np
import pandas as pd
from ultralytics import YOLO

SRC_IMG = r"D:\NIH-ChestXRay\nih_cross_allbbox\images\test"
SRC_LBL = r"D:\NIH-ChestXRay\nih_cross_allbbox\labels\test"
DST     = r"D:\NIH-ChestXRay\nih_eval6"          # 6 sınıflı geçici değerlendirme klasörü (otomatik oluşur)
TARGET  = [1, 3, 6, 8, 10, 12]   # Atelectasis, Cardiomegaly, Infiltration, Nodule/Mass, Pleural effusion, Pneumothorax

MODELS = {
    'Optimized': r"C:\Users\Ahmet\Desktop\best.pt",
    # 'Baseline': r"C:\...\baseline_best.pt",      # istersen baseline'ı da ekle
}


def prepare_dataset(names):
    img_dst = os.path.join(DST, 'images', 'test')
    lbl_dst = os.path.join(DST, 'labels', 'test')
    for d in (img_dst, lbl_dst):
        os.makedirs(d, exist_ok=True)
    cache = os.path.join(DST, 'labels', 'test.cache')
    if os.path.exists(cache):
        os.remove(cache)

    counts = {c: 0 for c in TARGET}
    n_img = n_with_gt = 0
    for f in os.listdir(SRC_IMG):
        if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        shutil.copy2(os.path.join(SRC_IMG, f), os.path.join(img_dst, f))
        n_img += 1
        stem = os.path.splitext(f)[0]
        keep = []
        lf = os.path.join(SRC_LBL, stem + '.txt')
        if os.path.exists(lf):
            for line in open(lf):
                p = line.split()
                if len(p) == 5 and int(p[0]) in TARGET:
                    keep.append(line.strip())
                    counts[int(p[0])] += 1
        with open(os.path.join(lbl_dst, stem + '.txt'), 'w') as o:
            o.write('\n'.join(keep) + ('\n' if keep else ''))
        n_with_gt += bool(keep)

    yaml_path = os.path.join(DST, 'data.yaml')
    with open(yaml_path, 'w') as y:
        y.write(f"path: {DST.replace(os.sep, '/')}\ntrain: images/test\nval: images/test\ntest: images/test\n"
                f"nc: {len(names)}\nnames:\n")
        for i in sorted(names):
            y.write(f"  {i}: {names[i]}\n")

    print(f"Görüntü sayısı: {n_img} | en az bir hedef-sınıf kutusu olan: {n_with_gt}")
    print("Hedef sınıf kutu sayıları:", {names[c]: counts[c] for c in TARGET}, "| toplam:", sum(counts.values()))
    return yaml_path


def evaluate(name, path, data_yaml, names):
    m = YOLO(path).val(data=data_yaml, imgsz=640, batch=16, conf=0.001, iou=0.7,
                       split='val', workers=0, plots=False, verbose=False)
    b = m.box
    P, R = b.mp, b.mr
    rows = [dict(Model=name, Class='ALL', P=P, R=R, F1=2*P*R/(P+R+1e-9),
                 mAP50=b.map50, AP75=b.map75, mAP50_95=b.map)]
    for i, c in enumerate(b.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        rows.append(dict(Model=name, Class=names[int(c)], P=p, R=r, F1=2*p*r/(p+r+1e-9),
                         mAP50=ap50, AP75=b.all_ap[i, 5], mAP50_95=ap))
    return rows


if __name__ == '__main__':
    first = next(iter(MODELS.values()))
    names = YOLO(first).names
    data_yaml = prepare_dataset(names)

    all_rows = []
    for nm, p in MODELS.items():
        if os.path.exists(p):
            all_rows += evaluate(nm, p, data_yaml, names)
        else:
            print("Model bulunamadı:", p)

    df = pd.DataFrame(all_rows).round(3)
    print("\n", df.to_string(index=False))
    df.to_csv(os.path.join(DST, 'nih_standard_metrics.csv'), index=False)