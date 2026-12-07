from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
from pathlib import Path
from tqdm import tqdm

class ChestXrayEvaluator:
    """
    Makaleye uyumlu Chest X-ray değerlendirici
    """
    
    def __init__(self, model_path, val_images_dir, val_labels_dir, class_names):
        """
        Parameters:
        -----------
        model_path: str
            Eğitilmiş YOLO model (.pt)
        val_images_dir: str
            Validation görüntüleri
        val_labels_dir: str
            Validation label'ları (YOLO format)
        class_names: list
            Sınıf isimleri
        """
        self.model_path = model_path
        self.val_images_dir = Path(val_images_dir)
        self.val_labels_dir = Path(val_labels_dir)
        self.class_names = class_names
        
        # Output klasörü
        self.output_dir = Path('evaluation_results')
        self.output_dir.mkdir(exist_ok=True)
    
    def yolo_to_coco_gt(self):
        """
        YOLO formatındaki ground truth'u COCO'ya çevir
        """
        print(f"\n{'='*60}")
        print("ADIM 1: Ground Truth Dönüşümü (YOLO → COCO)")
        print(f"{'='*60}")
        
        from PIL import Image
        
        coco_format = {
            "images": [],
            "annotations": [],
            "categories": []
        }
        
        # Kategoriler
        for idx, name in enumerate(self.class_names):
            coco_format['categories'].append({
                "id": idx,
                "name": name,
                "supercategory": "abnormality"
            })
        
        annotation_id = 0
        image_files = sorted(list(self.val_images_dir.glob("*.jpg")) + 
                           list(self.val_images_dir.glob("*.png")))
        
        for img_idx, img_file in enumerate(tqdm(image_files, desc="Converting GT")):
            # Görüntü boyutunu al
            img = Image.open(img_file)
            width, height = img.size
            
            coco_format['images'].append({
                "id": img_idx,
                "file_name": img_file.name,
                "width": width,
                "height": height
            })
            
            # Label dosyası
            label_file = self.val_labels_dir / f"{img_file.stem}.txt"
            
            if not label_file.exists():
                continue
            
            # YOLO labels oku
            with open(label_file, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    
                    class_id = int(parts[0])
                    x_center = float(parts[1]) * width
                    y_center = float(parts[2]) * height
                    bbox_width = float(parts[3]) * width
                    bbox_height = float(parts[4]) * height
                    
                    # COCO format: [x_min, y_min, width, height]
                    x_min = x_center - bbox_width / 2
                    y_min = y_center - bbox_height / 2
                    
                    area = bbox_width * bbox_height
                    
                    coco_format['annotations'].append({
                        "id": annotation_id,
                        "image_id": img_idx,
                        "category_id": class_id,
                        "bbox": [x_min, y_min, bbox_width, bbox_height],
                        "area": area,
                        "iscrowd": 0
                    })
                    
                    annotation_id += 1
        
        # Kaydet
        gt_json = self.output_dir / 'ground_truth_val.json'
        with open(gt_json, 'w') as f:
            json.dump(coco_format, f, indent=2)
        
        print(f"✅ Ground truth kaydedildi: {gt_json}")
        print(f"   Toplam görüntü: {len(coco_format['images'])}")
        print(f"   Toplam annotation: {len(coco_format['annotations'])}")
        
        return str(gt_json), coco_format
    
    def run_inference(self, gt_coco_json):
        """
        Model ile tahmin yap
        
        ⭐ ÖNEMLI: Düşük confidence threshold kullan!
        COCO evaluator zaten kendi filtrelemesini yapacak
        """
        print(f"\n{'='*60}")
        print("ADIM 2: Model Tahmini")
        print(f"{'='*60}")
        
        # ⭐ DÜŞÜK CONFIDENCE: Tüm tahminleri al
        # COCO evaluator zaten precision-recall curve hesaplar
        INFERENCE_CONF = 0.001  # Çok düşük, neredeyse her şeyi al
        INFERENCE_IOU = 0.5     # Makaleyle uyumlu
        IMG_SIZE = 640          # Makaleyle uyumlu
        
        print(f"Inference Parametreleri:")
        print(f"  - Confidence threshold: {INFERENCE_CONF} (düşük - metrik hesapları için)")
        print(f"  - IoU threshold: {INFERENCE_IOU}")
        print(f"  - Image size: {IMG_SIZE}")
        
        # Modeli yükle
        model = YOLO(self.model_path)
        print(f"✅ Model yüklendi: {self.model_path}")
        
        # GT'den filename -> image_id mapping
        with open(gt_coco_json, 'r') as f:
            gt_data = json.load(f)
        
        filename_to_id = {img['file_name']: img['id'] 
                         for img in gt_data['images']}
        
        # Tahmin yap
        results = model.predict(
            source=str(self.val_images_dir),
            conf=INFERENCE_CONF,  # ⭐ Düşük!
            iou=INFERENCE_IOU,
            imgsz=IMG_SIZE,
            save=False,
            verbose=False,
            stream=True
        )
        
        # COCO formatına çevir
        coco_predictions = []
        
        for result in tqdm(results, desc="Inference"):
            img_filename = Path(result.path).name
            
            if img_filename not in filename_to_id:
                print(f"⚠️  {img_filename} GT'de yok, atlanıyor")
                continue
            
            image_id = filename_to_id[img_filename]
            
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                
                coco_predictions.append({
                    'image_id': image_id,
                    'category_id': cls,
                    'bbox': [
                        float(x1),
                        float(y1),
                        float(x2 - x1),
                        float(y2 - y1)
                    ],
                    'score': conf
                })
        
        # Kaydet
        pred_json = self.output_dir / 'predictions_val.json'
        with open(pred_json, 'w') as f:
            json.dump(coco_predictions, f, indent=2)
        
        print(f"✅ Tahminler kaydedildi: {pred_json}")
        print(f"   Toplam detection: {len(coco_predictions)}")
        
        return str(pred_json)
    
    def evaluate(self, gt_json, pred_json):
        """
        COCO metriklerini hesapla
        
        Bu aşamada farklı IoU thresholdlarında (0.5, 0.75, vb.) 
        Average Precision hesaplanır
        """
        print(f"\n{'='*60}")
        print("ADIM 3: COCO Evaluation")
        print(f"{'='*60}")
        print("Not: AP50, AP75, mAP otomatik hesaplanacak")
        print("     (confidence threshold burada kullanılmıyor!)")
        print(f"{'='*60}\n")
        
        # COCO GT yükle
        coco_gt = COCO(gt_json)
        
        # COCO DT yükle
        coco_dt = coco_gt.loadRes(pred_json)
        
        # Evaluate
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Metrikleri çıkar
        metrics = {
            'mAP': coco_eval.stats[0],       # mAP @ IoU=0.50:0.95
            'AP50': coco_eval.stats[1],      # ⭐ AP @ IoU=0.50
            'AP75': coco_eval.stats[2],      # ⭐ AP @ IoU=0.75
            'AP_S': coco_eval.stats[3],      # AP small objects
            'AP_M': coco_eval.stats[4],      # AP medium objects
            'AP_L': coco_eval.stats[5],      # AP large objects
            'AR_max1': coco_eval.stats[6],   # AR given 1 detection
            'AR_max10': coco_eval.stats[7],  # AR given 10 detections
            'AR_max100': coco_eval.stats[8], # AR given 100 detections
            'AR_S': coco_eval.stats[9],      # AR small objects
            'AR_M': coco_eval.stats[10],     # AR medium objects
            'AR_L': coco_eval.stats[11],     # AR large objects
        }
        
        return metrics
    
    def print_table9_format(self, metrics, study_name="Your Model", 
                           dataset_split="Val-90/10%"):
        """
        Makale Table 9 formatında yazdır
        """
        print(f"\n{'='*80}")
        print("SONUÇLAR - TABLE 9 FORMATI")
        print(f"{'='*80}")
        
        print(f"\nStudy: {study_name}")
        print(f"Training/Validation: {dataset_split}")
        print(f"Model: {Path(self.model_path).name}")
        print(f"\n{'-'*80}")
        
        # Table 9'daki sütunlar
        print(f"{'Metric':<15} {'Value':>10}")
        print(f"{'-'*80}")
        print(f"{'mAP':<15} {metrics['mAP']:>10.3f}")
        print(f"{'AP50':<15} {metrics['AP50']:>10.3f}")  # ⭐ Bu IoU=0.5'teki AP
        print(f"{'AP75':<15} {metrics['AP75']:>10.3f}")
        print(f"{'AP_S':<15} {metrics['AP_S']:>10.3f}")
        print(f"{'AP_M':<15} {metrics['AP_M']:>10.3f}")
        print(f"{'AP_L':<15} {metrics['AP_L']:>10.3f}")
        print(f"{'AR_S':<15} {metrics['AR_S']:>10.3f}")
        print(f"{'AR_M':<15} {metrics['AR_M']:>10.3f}")
        print(f"{'AR_L':<15} {metrics['AR_L']:>10.3f}")
        print(f"{'='*80}\n")
        
        # Makale formatında tek satır
        print("Makale tablosuna eklemek için:")
        print(f"{study_name:<20} {dataset_split:<20} "
              f"{Path(self.model_path).stem:<15} "
              f"{metrics['mAP']:.3f}  {metrics['AP50']:.3f}  "
              f"{metrics['AP75']:.3f}  {metrics['AP_S']:.3f}  "
              f"{metrics['AP_M']:.3f}  {metrics['AP_L']:.3f}  "
              f"{metrics['AR_S']:.3f}  {metrics['AR_M']:.3f}  "
              f"{metrics['AR_L']:.3f}")
        print(f"{'='*80}\n")
    
    def run_full_evaluation(self):
        """
        Tam pipeline'ı çalıştır
        """
        print("\n" + "🚀 " + "="*58)
        print("   CHEST X-RAY EVALUATION PIPELINE")
        print("="*60 + "\n")
        
        # 1. GT'yi COCO'ya çevir
        gt_json, _ = self.yolo_to_coco_gt()
        
        # 2. Tahmin yap
        pred_json = self.run_inference(gt_json)
        
        # 3. Değerlendir
        metrics = self.evaluate(gt_json, pred_json)
        
        # 4. Sonuçları göster
        self.print_table9_format(metrics)
        
        # 5. Detaylı rapora kaydet
        report_file = self.output_dir / 'evaluation_report.txt'
        with open(report_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("CHEST X-RAY EVALUATION REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Model: {self.model_path}\n")
            f.write(f"Validation Images: {self.val_images_dir}\n\n")
            f.write("METRICS:\n")
            f.write("-"*80 + "\n")
            for key, value in metrics.items():
                f.write(f"{key:<20}: {value:.3f}\n")
        
        print(f"✅ Detaylı rapor kaydedildi: {report_file}")
        
        return metrics


# ============================================================================
# KULLANIM ÖRNEĞİ
# ============================================================================

if __name__ == "__main__":
    
    # Sınıf isimlerinizi buraya yazın
    class_names = [
        'Aortic enlargement',
        'Atelectasis',
        'Calcification',
        'Cardiomegaly',
        'Consolidation',
        'ILD',
        'Infiltration',
        'Lung Opacity',
        'Nodule/Mass',
        'Other lesion',
        'Pleural effusion',
        'Pleural thickening',
        'Pneumothorax',
        'Pulmonary fibrosis'
    ]
    
    # Evaluator oluştur
    evaluator = ChestXrayEvaluator(
        model_path=r'C:\Users\Ahmet\Desktop\ÜNİ\eğitim sonuçları\Best\weights\best.pt',           # Modelinizin yolu
        val_images_dir=r'C:/Users/Ahmet/Desktop/BMT-360/work/base_vindr/images/val', # Val görüntüleri
        val_labels_dir=r'C:/Users/Ahmet/Desktop/BMT-360/work/base_vindr/labels/val', # Val labels
        class_names=class_names
    )
    
    # Tam değerlendirme
    metrics = evaluator.run_full_evaluation()