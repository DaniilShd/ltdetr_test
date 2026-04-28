#!/usr/bin/env python3
"""
================================================================================
МАГИСТЕРСКАЯ ДИССЕРТАЦИЯ: ПРОВЕРКА ПОЛЬЗЫ СИНТЕТИЧЕСКИХ ДАННЫХ В LT-DETR
(ВЕРСИЯ V7 DIRECT — СИНТЕТИКА НАПРЯМУЮ В ДЕТЕКТОРЕ)
================================================================================

ГИПОТЕЗА: Добавление синтетических данных в обучающую выборку LT-DETR
улучшает качество детекции по сравнению с обучением только на реальных данных.

ЭКСПЕРИМЕНТЫ:
  A. BASELINE:  LT-DETR на original (1283 реальных)
  B. SYNTHETIC: LT-DETR на original + synthetic (5132 изображений)

ОБА С FROZEN BACKBONE (без дообучения) — проверяем ТОЛЬКО влияние данных.

ОЖИДАЕМЫЙ РЕЗУЛЬТАТ:
  B > A — синтетика помогает при прямом добавлении в обучающую выборку

================================================================================
ОТЛИЧИЯ ОТ V6:
  1. УБРАНО прокси-дообучение бэкбона (multilabel classification)
  2. Бэкбон ВСЕГДА frozen (без дообучения)
  3. Синтетика добавляется НАПРЯМУЮ в LT-DETR train
  4. Всего 2 эксперимента вместо 3 (быстрее)
  5. Сохранены: val/test на real, метрики mAP@50/mAP@75
================================================================================

СТРУКТУРА ДАННЫХ:
  data/
  ├── original/
  │   ├── train/images + labels/   ← 1283 реальных
  │   ├── val/images + labels/     ← ТОЛЬКО реальные
  │   └── test/images + labels/    ← ТОЛЬКО реальные
  └── synthetic/
      └── train/images + labels/   ← 3849 синтетических

ПРАВИЛО: val и test ВСЕГДА из original.
================================================================================
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import yaml
from tqdm import tqdm
import random
from datetime import datetime
import json
import numpy as np
from collections import defaultdict
import warnings
import shutil
import traceback
from typing import Dict, List, Tuple, Optional
from torchvision.ops import box_iou
warnings.filterwarnings('ignore')

import lightly_train
from config import config as main_config

# ================= CONFIG =================
class Config:
    """Конфигурация для прямой проверки синтетики."""
    
    backbone_name = 'facebook/dinov2-small'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Параметры LT-DETR
    max_steps = 2000
    val_every_steps = 400
    
    # Пути к данным
    data_paths = {
        'original': Path("./data/original"),
        'synthetic': Path("./data/synthetic_v5"),
    }
    
    val_path = Path("./data/original/val")
    test_path = Path("./data/original/test")
    
    num_classes = 4
    class_names = {
        0: "defect_type_1",
        1: "defect_type_2",
        2: "defect_type_3",
        3: "defect_type_4"
    }
    
    # ДВА ЭКСПЕРИМЕНТА: с синтетикой и без
    experiments = {
        'A_baseline_real_only': {
            'ltdetr_train': ['original'],
        },
        'B_with_synthetic': {
            'ltdetr_train': ['original', 'synthetic'],
        },
    }
    
    seed = 42
    results_dir = Path("./synthetic_direct_results_v7")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

config = Config()

# Seed
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)

config.results_dir.mkdir(exist_ok=True)


# ================= ПОДГОТОВКА ДАННЫХ =================
def prepare_lightly_dataset(base_dir: Path, train_sources: list, config):
    """Подготавливает данные для LightlyTrain."""
    
    if base_dir.exists():
        shutil.rmtree(base_dir)
    
    for split in ['train', 'val', 'test']:
        (base_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (base_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # TRAIN
    print(f"   LT-DETR train sources: {train_sources}")
    for source in train_sources:
        src_dir = config.data_paths[source] / "train"
        _copy_split(src_dir, base_dir / "train")
    
    train_imgs = len(list((base_dir / 'train' / 'images').glob('*')))
    print(f"   Training images: {train_imgs}")
    
    # VAL (всегда real)
    print(f"   Val source: data/original/val (real data only)")
    _copy_split(config.val_path, base_dir / "val")
    val_imgs = len(list((base_dir / 'val' / 'images').glob('*')))
    print(f"   Validation images: {val_imgs}")
    
    # TEST (всегда real)
    print(f"   Test source: data/original/test (real data only)")
    _copy_split(config.test_path, base_dir / "test")
    test_imgs = len(list((base_dir / 'test' / 'images').glob('*')))
    print(f"   Test images: {test_imgs}")


def _copy_split(src_dir: Path, dst_dir: Path):
    """Копирует изображения и метки."""
    src_images = src_dir / "images"
    src_labels = src_dir / "labels"
    
    if not src_images.exists():
        print(f"⚠️  {src_images} not found")
        return
    
    for img_file in src_images.glob("*"):
        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            shutil.copy2(img_file, dst_dir / "images" / img_file.name)
    
    if src_labels.exists():
        for lbl_file in src_labels.glob("*.txt"):
            if list((dst_dir / "images").glob(f"{lbl_file.stem}.*")):
                shutil.copy2(lbl_file, dst_dir / "labels" / lbl_file.name)


def create_data_yaml(dataset_path: Path, output_path: Path, num_classes: int, class_names: dict):
    """Создаёт data.yaml."""
    data_config = {
        'format': 'yolo',
        'path': str(dataset_path.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': num_classes,
        'names': {i: class_names[i] for i in range(num_classes)}
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
    
    return output_path


# ================= ОЦЕНКА МОДЕЛИ =================
def evaluate_lightly_model(model, test_path: Path, conf_threshold: float = 0.25):
    """Оценка модели на тестовых данных."""
    
    images_dir = test_path / "images"
    labels_dir = test_path / "labels"
    
    if not images_dir.exists():
        print(f"❌ Test images not found: {images_dir}")
        return {'mAP@50': 0.0, 'mAP@75': 0.0}
    
    all_preds = []
    all_gts = []
    
    image_files = sorted([f for f in images_dir.glob("*") 
                         if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    print(f"   Evaluating on {len(image_files)} test images...")
    
    model.eval()
    
    for img_path in tqdm(image_files, desc="   Testing"):
        try:
            with torch.no_grad():
                results = model.predict(str(img_path))
        except Exception as e:
            continue
        
        if isinstance(results, dict):
            labels = results.get('labels', torch.tensor([]))
            bboxes = results.get('bboxes', torch.tensor([]))
            scores = results.get('scores', torch.tensor([]))
            
            if isinstance(labels, torch.Tensor): labels = labels.cpu().numpy()
            if isinstance(bboxes, torch.Tensor): bboxes = bboxes.cpu().numpy()
            if isinstance(scores, torch.Tensor): scores = scores.cpu().numpy()
            
            for box, score, label in zip(bboxes, scores, labels):
                if float(score) >= conf_threshold:
                    all_preds.append({
                        'image_id': img_path.stem,
                        'bbox': box.tolist() if hasattr(box, 'tolist') else list(box),
                        'class': int(label),
                        'confidence': float(score)
                    })
        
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
                        xc, yc, w, h = map(float, parts[1:5])
                        x1 = max(0, (xc - w/2) * img_w)
                        y1 = max(0, (yc - h/2) * img_h)
                        x2 = min(img_w, (xc + w/2) * img_w)
                        y2 = min(img_h, (yc + h/2) * img_h)
                        if x2 > x1 and y2 > y1:
                            all_gts.append({
                                'image_id': img_path.stem,
                                'bbox': [x1, y1, x2, y2],
                                'class': cls
                            })
            except:
                continue
    
    if len(all_preds) == 0 or len(all_gts) == 0:
        return {'mAP@50': 0.0, 'mAP@75': 0.0}
    
    iou_thresholds = [0.5, 0.75]
    all_aps = {iou_thr: [] for iou_thr in iou_thresholds}
    
    for iou_threshold in iou_thresholds:
        for cls in range(config.num_classes):
            ap = _compute_ap_for_class(all_preds, all_gts, cls, iou_threshold)
            all_aps[iou_threshold].append(ap)
    
    return {
        'mAP@50': float(np.mean(all_aps[0.5])),
        'mAP@75': float(np.mean(all_aps[0.75])),
    }


def _compute_ap_for_class(preds, gts, cls, iou_threshold):
    """Вычисляет Average Precision для одного класса."""
    cls_preds = [p for p in preds if p['class'] == cls]
    cls_gts = [g for g in gts if g['class'] == cls]
    
    if len(cls_gts) == 0 or len(cls_preds) == 0:
        return 0.0
    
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
        best_iou = ious[best_iou_idx].item()
        
        if best_iou >= iou_threshold:
            tp[pred_idx] = 1
            gt_matched[img_id].add(img_gts[best_iou_idx][0])
        else:
            fp[pred_idx] = 1
    
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    recalls = tp_cumsum / len(cls_gts)
    precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)
    
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        if np.any(recalls >= t):
            ap += np.max(precisions[recalls >= t]) / 101.0
    
    return float(ap)


# ================= MAIN =================
def main():
    print("=" * 80)
    print("🎯 ПРОВЕРКА ПОЛЬЗЫ СИНТЕТИКИ: ПРЯМОЕ ДОБАВЛЕНИЕ В LT-DETR")
    print("   ВЕРСИЯ V7 DIRECT — FROZEN BACKBONE")
    print("=" * 80)
    print(f"📋 Backbone: {config.backbone_name} (FROZEN)")
    print(f"📋 A: original only (1283 images)")
    print(f"📋 B: original + synthetic (5132 images)")
    print(f"📋 Validation: data/original/val (real only)")
    print(f"📋 Test: data/original/test (real only)")
    
    # Проверка данных
    print("\n📂 Checking data...")
    for name, path in config.data_paths.items():
        train_imgs = path / "train" / "images"
        if train_imgs.exists():
            print(f"   ✓ {name}/train: {len(list(train_imgs.glob('*')))} images")
        else:
            print(f"   ⚠️  {name}/train: NOT FOUND")
    
    val_imgs = config.val_path / "images"
    test_imgs = config.test_path / "images"
    print(f"   ✓ val: {len(list(val_imgs.glob('*'))) if val_imgs.exists() else 'NOT FOUND'} images")
    print(f"   ✓ test: {len(list(test_imgs.glob('*'))) if test_imgs.exists() else 'NOT FOUND'} images")
    
    all_results = []
    
    for exp_name, exp_config in config.experiments.items():
        print(f"\n{'=' * 70}")
        print(f"📋 EXPERIMENT: {exp_name}")
        print(f"   Backbone: FROZEN (no finetuning)")
        print(f"   LT-DETR train: {exp_config['ltdetr_train']}")
        print(f"{'=' * 70}")
        
        try:
            # Шаг 1: Подготовка данных
            print("\n[1/3] Preparing dataset...")
            temp_dir = config.results_dir / f"dataset_{exp_name}"
            prepare_lightly_dataset(temp_dir, exp_config['ltdetr_train'], config)
            
            # Шаг 2: Обучение LT-DETR
            print("\n[2/3] Training LT-DETR...")
            out_dir = config.results_dir / f"ltdetr_{exp_name}"
            data_yaml_path = out_dir / "data.yaml"
            create_data_yaml(temp_dir, data_yaml_path, config.num_classes, config.class_names)
            
            precision = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "16-mixed"
            
            train_params = {
                "out": str(out_dir.absolute()),
                "model": main_config.model_name,
                "data": str(data_yaml_path.absolute()),
                "seed": config.seed,
                "precision": precision,
                "steps": config.max_steps,
                "overwrite": True,
                "batch_size": 4,
                "model_args": {
                    "lr": 0.0001,
                    "backbone_freeze": True,  # FROZEN — бэкбон не обучается
                    "backbone_lr_factor": 1.0,
                },
                "logger_args": {
                    "val_every_num_steps": config.val_every_steps,
                },
                "save_checkpoint_args": {
                    "save_best": True,
                    "save_last": True,
                },
            }
            
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "train_config.yaml", 'w') as f:
                yaml.dump(train_params, f, default_flow_style=False)
            
            start_time = datetime.now()
            lightly_train.train_object_detection(**train_params)
            training_time = (datetime.now() - start_time).total_seconds() / 3600
            
            # Шаг 3: Оценка
            print("\n[3/3] Evaluating on test set...")
            
            best_model_path = None
            for p in [out_dir / "exported_models" / "exported_best.pt",
                       out_dir / "exported_models" / "exported_last.pt"]:
                if p.exists():
                    best_model_path = p
                    break
            
            if best_model_path is None:
                raise FileNotFoundError(f"No exported model found")
            
            model = lightly_train.load_model(str(best_model_path))
            metrics = evaluate_lightly_model(model, config.test_path)
            
            result = {
                'experiment': exp_name,
                'backbone': 'frozen',
                'ltdetr_train_data': '+'.join(exp_config['ltdetr_train']),
                'num_train_images': len(list((temp_dir / 'train' / 'images').glob('*'))),
                'test_metrics': metrics,
                'training_time_hours': round(training_time, 3),
                'status': 'completed'
            }
            
            all_results.append(result)
            
            with open(out_dir / "metrics.json", 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            print(f"\n{'─' * 50}")
            print(f"📊 {exp_name}:")
            print(f"   mAP@50: {metrics['mAP@50']:.4f}")
            print(f"   mAP@75: {metrics['mAP@75']:.4f}")
            print(f"   Training time: {training_time:.2f}h")
            print(f"{'─' * 50}")
            
            del model
            torch.cuda.empty_cache()
            shutil.rmtree(temp_dir, ignore_errors=True)
            
        except Exception as e:
            print(f"\n❌ Error in {exp_name}: {e}")
            traceback.print_exc()
            try:
                torch.cuda.empty_cache()
                if 'temp_dir' in locals():
                    shutil.rmtree(temp_dir, ignore_errors=True)
            except:
                pass
            continue
    
    # Финальные результаты
    print("\n" + "=" * 80)
    print("📊 RESULTS: DOES SYNTHETIC DATA HELP?")
    print("=" * 80)
    
    if len(all_results) == 2:
        a_result = all_results[0]
        b_result = all_results[1]
        
        a_map50 = a_result['test_metrics']['mAP@50']
        a_map75 = a_result['test_metrics']['mAP@75']
        b_map50 = b_result['test_metrics']['mAP@50']
        b_map75 = b_result['test_metrics']['mAP@75']
        
        delta50 = b_map50 - a_map50
        delta75 = b_map75 - a_map75
        
        print(f"\n{'Experiment':<35} {'Images':<10} {'mAP@50':<10} {'mAP@75':<10}")
        print("-" * 70)
        print(f"{'A (real only)':<35} {1283:<10} {a_map50:<10.4f} {a_map75:<10.4f}")
        print(f"{'B (real + synthetic)':<35} {5132:<10} {b_map50:<10.4f} {b_map75:<10.4f}")
        
        print(f"\n{'─' * 70}")
        print(f"📈 IMPROVEMENT FROM SYNTHETIC DATA:")
        print(f"   ΔmAP@50: {delta50:+.4f}")
        print(f"   ΔmAP@75: {delta75:+.4f}")
        
        if delta50 > 0 and delta75 > 0:
            print(f"\n✅ CONCLUSION: Synthetic data IMPROVES detection!")
            print(f"   Adding {3849} synthetic images gave +{delta50:.4f} mAP@50")
        elif delta50 > 0 or delta75 > 0:
            print(f"\n⚠️  CONCLUSION: Mixed results — synthetic helps partially")
        else:
            print(f"\n❌ CONCLUSION: Synthetic data does NOT help (or needs tuning)")
            print(f"   Possible reasons: domain gap, quality of synthetic data, etc.")
        
        results_path = config.results_dir / f"results_v7_{config.timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump({
                'experiments': all_results,
                'improvement': {
                    'delta_mAP50': delta50,
                    'delta_mAP75': delta75,
                },
                'conclusion': 'synthetic_helps' if delta50 > 0 else 'no_improvement'
            }, f, indent=2, default=str)
        print(f"\n💾 Results saved to: {results_path}")
    
    else:
        print("❌ Not enough results to compare (need both A and B)")


if __name__ == "__main__":
    main()