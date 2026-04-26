#!/usr/bin/env python3
"""
Скрипт для оценки всех обученных моделей LT-DETR на тестовом датасете.
Проходит по всем моделям в указанной директории и вычисляет mAP.
"""

import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm
from PIL import Image
import lightly_train
import pandas as pd

# ================= КОНФИГУРАЦИЯ =================
# Путь к папке с моделями (замени на свой)
MODELS_DIR = Path("results_ltdetr_experiment/experiment_20260425_184301/models")

# Путь к тестовым данным
TEST_PATH = Path("./data/original/test")

# Количество классов
NUM_CLASSES = 4

# Имена классов
CLASS_NAMES = {
    0: "defect_type_1",
    1: "defect_type_2",
    2: "defect_type_3",
    3: "defect_type_4"
}

# Порог уверенности
CONF_THRESHOLD = 0.25

# ================= ФУНКЦИИ =================

def compute_coco_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style Average Precision (101-point interpolation)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    
    return float(ap)


def load_model(model_path: Path):
    """Загружает модель LT-DETR."""
    print(f"   📦 Loading: {model_path}")
    
    if model_path.suffix == '.pt':
        model = lightly_train.load_model(str(model_path))
    elif model_path.suffix == '.ckpt':
        # Для чекпоинтов Lightning
        model = lightly_train.load_model(str(model_path))
    else:
        raise ValueError(f"Unknown model format: {model_path.suffix}")
    
    model.eval()
    return model


def evaluate_single_model(model, data_path: Path, conf_threshold: float = 0.25):
    """
    Оценка одной модели на тестовом датасете.
    """
    images_dir = data_path / "images"
    labels_dir = data_path / "labels"
    
    all_preds = []
    all_gts = []
    skipped_empty = 0
    
    image_files = sorted([f for f in images_dir.glob("*") 
                         if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    if not image_files:
        return None
    
    for img_path in tqdm(image_files, desc="   Evaluating", leave=False):
        # Predict
        try:
            with torch.no_grad():
                results = model.predict(str(img_path))
        except Exception:
            continue
        
        # Обработка предсказаний
        if isinstance(results, dict):
            labels = results.get('labels', torch.tensor([]))
            bboxes = results.get('bboxes', torch.tensor([]))
            scores = results.get('scores', torch.tensor([]))
            
            if isinstance(labels, torch.Tensor):
                labels = labels.cpu().numpy()
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.cpu().numpy()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
            
            if len(bboxes) == 0:
                skipped_empty += 1
            else:
                for box, score, label in zip(bboxes, scores, labels):
                    if float(score) >= conf_threshold:
                        all_preds.append({
                            'image_id': img_path.stem,
                            'bbox': box.tolist() if hasattr(box, 'tolist') else list(box),
                            'class': int(label),
                            'confidence': float(score)
                        })
        
        # Ground truth
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            try:
                with Image.open(img_path) as img:
                    img_w, img_h = img.size
                
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        
                        cls = int(float(parts[0]))
                        x_center, y_center, w, h = map(float, parts[1:5])
                        
                        x1 = max(0, (x_center - w/2) * img_w)
                        y1 = max(0, (y_center - h/2) * img_h)
                        x2 = min(img_w, (x_center + w/2) * img_w)
                        y2 = min(img_h, (y_center + h/2) * img_h)
                        
                        if x2 > x1 and y2 > y1:
                            all_gts.append({
                                'image_id': img_path.stem,
                                'bbox': [x1, y1, x2, y2],
                                'class': cls
                            })
            except Exception:
                continue
    
    # Метрики
    num_preds = len(all_preds)
    num_gts = len(all_gts)
    
    if num_preds == 0 or num_gts == 0:
        return {
            'mAP@50': 0.0,
            'mAP@75': 0.0,
            'per_class_AP@50': [0.0] * NUM_CLASSES,
            'per_class_AP@75': [0.0] * NUM_CLASSES,
            'num_predictions': num_preds,
            'num_ground_truth': num_gts,
            'skipped_empty': skipped_empty,
            'total_images': len(image_files),
            'has_predictions': False
        }
    
    # Вычисление mAP
    from torchvision.ops import box_iou
    
    results_dict = {}
    
    for iou_threshold in [0.5, 0.75]:
        per_class_ap = []
        
        for cls in range(NUM_CLASSES):
            cls_preds = [p for p in all_preds if p['class'] == cls]
            cls_gts = [g for g in all_gts if g['class'] == cls]
            
            if len(cls_gts) == 0 or len(cls_preds) == 0:
                per_class_ap.append(0.0)
                continue
            
            cls_preds.sort(key=lambda x: x['confidence'], reverse=True)
            
            tp = np.zeros(len(cls_preds))
            fp = np.zeros(len(cls_preds))
            gt_matched = defaultdict(set)
            
            for pred_idx, pred in enumerate(cls_preds):
                img_id = pred['image_id']
                img_gts = [(gt_idx, g) for gt_idx, g in enumerate(cls_gts)
                          if g['image_id'] == img_id and gt_idx not in gt_matched[img_id]]
                
                if not img_gts:
                    fp[pred_idx] = 1
                    continue
                
                pred_box = torch.tensor([pred['bbox']])
                gt_boxes = torch.tensor([g[1]['bbox'] for g in img_gts])
                ious = box_iou(pred_box, gt_boxes)[0]
                
                best_iou_idx = ious.argmax().item()
                
                if ious[best_iou_idx] >= iou_threshold:
                    tp[pred_idx] = 1
                    gt_matched[img_id].add(img_gts[best_iou_idx][0])
                else:
                    fp[pred_idx] = 1
            
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            recalls = tp_cumsum / len(cls_gts)
            precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)
            
            ap = compute_coco_ap(recalls, precisions)
            per_class_ap.append(ap)
        
        key = f'mAP@50' if iou_threshold == 0.5 else f'mAP@75'
        results_dict[key] = float(np.mean(per_class_ap))
        results_dict[f'per_class_AP@{int(iou_threshold*100)}'] = [float(ap) for ap in per_class_ap]
    
    results_dict.update({
        'num_predictions': num_preds,
        'num_ground_truth': num_gts,
        'skipped_empty': skipped_empty,
        'total_images': len(image_files),
        'has_predictions': True
    })
    
    return results_dict


def find_models(models_dir: Path):
    """Находит все файлы моделей в директории."""
    models = []
    
    # Ищем exported модели
    for model_dir in models_dir.iterdir():
        if model_dir.is_dir():
            # exported_models/exported_best.pt
            exported = model_dir / "exported_models" / "exported_best.pt"
            if exported.exists():
                models.append((model_dir.name, exported))
            else:
                # checkpoints/*.ckpt
                checkpoints = model_dir / "checkpoints"
                if checkpoints.exists():
                    ckpt_files = list(checkpoints.glob("*.ckpt"))
                    if ckpt_files:
                        latest = max(ckpt_files, key=lambda p: p.stat().st_mtime)
                        models.append((model_dir.name, latest))
    
    return models


def main():
    print("="*80)
    print("🔍 ОЦЕНКА ВСЕХ МОДЕЛЕЙ LT-DETR")
    print("="*80)
    print(f"📁 Models dir: {MODELS_DIR}")
    print(f"📁 Test data: {TEST_PATH}")
    print(f"🎯 Confidence threshold: {CONF_THRESHOLD}")
    
    # Ищем модели
    models = find_models(MODELS_DIR)
    
    if not models:
        print(f"\n❌ No models found in {MODELS_DIR}")
        return
    
    print(f"\n📊 Found {len(models)} models")
    print("-"*80)
    
    # Оцениваем каждую модель
    all_results = []
    
    for name, model_path in models:
        print(f"\n{'='*60}")
        print(f"🔬 {name}")
        print(f"   Model: {model_path}")
        
        try:
            # Загружаем модель
            model = load_model(model_path)
            
            # Оцениваем
            metrics = evaluate_single_model(model, TEST_PATH, CONF_THRESHOLD)
            
            if metrics:
                # Определяем тип эксперимента из имени
                if 'real' in name.lower() and 'synth' not in name.lower():
                    exp_type = 'baseline'
                elif 'synth' in name.lower() and 'real' not in name.lower():
                    exp_type = 'synthetic_only'
                elif 'aug' in name.lower():
                    exp_type = 'augmented'
                else:
                    exp_type = 'mixed'
                
                result = {
                    'experiment': name,
                    'type': exp_type,
                    'model_path': str(model_path),
                    **metrics
                }
                
                all_results.append(result)
                
                # Вывод
                status = "✅" if metrics.get('has_predictions') else "⚠️ "
                print(f"   {status} mAP@50: {metrics['mAP@50']:.4f}")
                print(f"   {status} mAP@75: {metrics['mAP@75']:.4f}")
                print(f"   Predictions: {metrics['num_predictions']}")
                print(f"   GT objects: {metrics['num_ground_truth']}")
            
            # Очистка памяти
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            all_results.append({
                'experiment': name,
                'type': 'unknown',
                'model_path': str(model_path),
                'error': str(e)
            })
    
    # Сохраняем результаты
    if all_results:
        output_dir = MODELS_DIR.parent
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # JSON
        json_path = output_dir / f"models_evaluation_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        # CSV
        df_rows = []
        for r in all_results:
            if 'mAP@50' in r:
                df_rows.append({
                    'Experiment': r['experiment'],
                    'Type': r['type'],
                    'mAP@50': r['mAP@50'],
                    'mAP@75': r['mAP@75'],
                    'Predictions': r.get('num_predictions', 0),
                    'GT_Objects': r.get('num_ground_truth', 0),
                    'Has_Predictions': r.get('has_predictions', False)
                })
        
        if df_rows:
            df = pd.DataFrame(df_rows)
            csv_path = output_dir / f"models_evaluation_{timestamp}.csv"
            df.to_csv(csv_path, index=False)
            print(f"\n💾 CSV saved to {csv_path}")
        
        print(f"💾 JSON saved to {json_path}")
        
        # Сводка
        print("\n" + "="*80)
        print("📊 СВОДКА РЕЗУЛЬТАТОВ")
        print("="*80)
        print(f"\n{'Experiment':<40} {'Type':<15} {'mAP@50':<10} {'mAP@75':<10} {'Preds':<8}")
        print("-"*85)
        
        for r in sorted(all_results, key=lambda x: x.get('mAP@50', 0), reverse=True):
            if 'mAP@50' in r:
                print(f"{r['experiment']:<40} {r['type']:<15} "
                      f"{r['mAP@50']:<10.4f} {r['mAP@75']:<10.4f} "
                      f"{r.get('num_predictions', 0):<8}")
            else:
                print(f"{r['experiment']:<40} {'ERROR':<15} {'---':<10} {'---':<10} {'---':<8}")
        
        # Статистика по типам
        print(f"\n📊 По типам экспериментов:")
        print("-"*60)
        by_type = defaultdict(list)
        for r in all_results:
            if 'mAP@50' in r:
                by_type[r['type']].append(r['mAP@50'])
        
        for etype, values in by_type.items():
            print(f"  {etype}:")
            print(f"    Mean mAP@50: {np.mean(values):.4f} ± {np.std(values):.4f}")
            print(f"    Min: {np.min(values):.4f}, Max: {np.max(values):.4f}")
            print(f"    n: {len(values)}")


if __name__ == "__main__":
    main()