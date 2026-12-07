import os
from ultralytics import YOLO
import numpy as np

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
        
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

if __name__ == '__main__':
    model_path = r"C:\Users\Ahmet\Desktop\BMT-360\best.pt"
    nih_images_dir = r"D:\NIH-ChestXRay\nih_cross_allbbox\images\test" 
    gt_labels_dir = r"D:\NIH-ChestXRay\nih_cross_allbbox\labels\test" 
    
    iou_thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    
    # ------------------------------------------------------------------------
    # [TAM EŞLEŞME GÜNCELLEMESİ]: Senin .yaml dosyandaki index numaralarıyla 
    # makaledeki 6 hastalığın birebir eşleşmiş hali:
    # 1: Atelectasis, 3: Cardiomegaly, 6: Infiltration, 8: Nodule/Mass, 10: Pleural effusion, 12: Pneumothorax
    # ------------------------------------------------------------------------
    target_classes = [1, 3, 6, 8, 10, 12] 
    
    print(f"[INFO] Loading model from: {model_path}")
    model = YOLO(model_path)
    
    print(f"[INFO] Running model prediction on images from: {nih_images_dir}")
    results = model.predict(
        source=nih_images_dir,
        imgsz=640,
        conf=0.5,  # Davranışsal olarak YOLOX 0.50'ye eşdeğer katılık filtresi
        classes=target_classes,
        save=False,
        plots=False,
        verbose=False
    )
    
    class_names = results[0].names
    metric_tracker = {cid: {t: [] for t in iou_thresholds} for cid in target_classes}
    
    print("[INFO] Evaluating custom IoU thresholds against real Ground Truth files...")
    
    for res in results:
        img_name = os.path.splitext(os.path.basename(res.path))[0]
        label_file = os.path.join(gt_labels_dir, f"{img_name}.txt")
        
        if not os.path.exists(label_file):
            continue  
            
        gt_boxes_per_class = {cid: [] for cid in target_classes}
        img_h, img_w = res.orig_shape
        
        with open(label_file, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cid = int(parts[0])
                    if cid in target_classes:
                        x_c, y_c, w, h = map(float, parts[1:])
                        x1 = (x_c - w/2) * img_w
                        y1 = (y_c - h/2) * img_h
                        x2 = (x_c + w/2) * img_w
                        y2 = (y_c + h/2) * img_h
                        gt_boxes_per_class[cid].append([x1, y1, x2, y2])
                        
        pred_boxes = res.boxes.xyxy.cpu().numpy()
        pred_cls = res.boxes.cls.cpu().numpy()
        
        for cid in target_classes:
            cid_gts = gt_boxes_per_class[cid]
            if len(cid_gts) == 0:
                continue
                
            cid_preds = pred_boxes[pred_cls == cid]
            
            if len(cid_preds) == 0:
                for t in iou_thresholds:
                    metric_tracker[cid][t].append(0.0)
                continue
                
            for gt_b in cid_gts:
                max_iou = 0.0
                for pr_b in cid_preds:
                    iou = calculate_iou(gt_b, pr_b)
                    if iou > max_iou:
                        max_iou = iou
                        
                for t in iou_thresholds:
                    success_score = 1.0 if max_iou >= t else 0.0
                    metric_tracker[cid][t].append(success_score)

    print("\n" + "="*95)
    print("Table 7. Corrected Cross-Dataset Performance Matrix (BBox Subset - Exact 6 Classes Match)")
    print("="*95)
    
    # Başlık
    header = f"{'Label':<25}"
    for t in iou_thresholds:
        header += f" | {t:.1f} IoU"
    print(header)
    print("-"*95)
    
    iou_summary = {t: [] for t in iou_thresholds}
    
    # Sadece senin .yaml dosyandan filtrelediğimiz 6 temel sınıfı basıyoruz
    for cid in target_classes:
        cname = class_names[cid]
        row_str = f"{cname:<25}"
        
        for t in iou_thresholds:
            scores = metric_tracker[cid][t]
            accuracy = np.mean(scores) if len(scores) > 0 else 0.0
            row_str += f" | {accuracy:<7.3f}"
            iou_summary[t].append(accuracy)
            
        print(row_str)
        
    print("-"*95)
    
    # Genel Ortalama
    avg_str = f"{'Average':<25}"
    for t in iou_thresholds:
        total_avg = np.mean(iou_summary[t]) if len(iou_summary[t]) > 0 else 0.0
        avg_str += f" | {total_avg:<7.3f}"
    print(avg_str)
    print("="*95)