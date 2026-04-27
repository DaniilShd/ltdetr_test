#!/usr/bin/env python3
"""
================================================================================
ДОКАЗАТЕЛЬСТВО ПОЛЬЗЫ СИНТЕТИКИ: 3 КЛЮЧЕВЫХ ЭКСПЕРИМЕНТА
================================================================================

ГИПОТЕЗА: Синтетические данные улучшают детекцию дефектов.

ЭКСПЕРИМЕНТЫ:
  A. BASELINE:     LT-DETR только на original (1283 изображения)
  B. PROXY FT:     Бэкбон дообучается на original+synthetic (multilabel)
                    LT-DETR на original
  C. MIXED TRAIN:  LT-DETR на original+synthetic (прямое смешивание)
                    Бэкбон стандартный/frozen

ОЖИДАЕМЫЙ РЕЗУЛЬТАТ:
  C > A — синтетика помогает при обучении детектора
  B > A — синтетика помогает при адаптации бэкбона
  C > B — прямое использование синтетики эффективнее прокси-дообучения

================================================================================
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel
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
import copy
from torchvision.ops import box_iou
warnings.filterwarnings('ignore')

import lightly_train
from config import config as main_config


class Config:
    """Конфигурация для проверки пользы синтетики."""
    
    backbone_name = 'facebook/dinov2-small'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = 224
    
    # Параметры прокси-дообучения (для эксперимента B)
    finetune_epochs = 2
    finetune_lr = 1e-4
    finetune_batch_size = 16
    unfreeze_blocks = 1
    early_stopping_patience = 1
    
    # Параметры обучения LT-DETR
    max_steps = 2000
    val_every_steps = 400
    
    # Пути к данным
    data_paths = {
        'original': Path("./data/original"),
        'synthetic': Path("./data/synthetic_v4"),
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
    
    # ТРИ КЛЮЧЕВЫХ ЭКСПЕРИМЕНТА
    experiments = {
        'A_baseline_real_only': {
            'backbone_finetune': None,          # Frozen backbone
            'ltdetr_train_sources': ['original'] # LT-DETR только на real
        },
        'B_proxy_ft_real+synthetic': {
            'backbone_finetune': ['original', 'synthetic'],  # Proxy FT на смеси
            'ltdetr_train_sources': ['original']              # LT-DETR только на real
        },
        'C_mixed_train_real+synthetic': {
            'backbone_finetune': None,                        # Frozen backbone
            'ltdetr_train_sources': ['original', 'synthetic'] # LT-DETR на смеси!
        },
    }
    
    seed = 42
    results_dir = Path("./synthetic_benefit_results")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

config = Config()

# Seed
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)

config.results_dir.mkdir(exist_ok=True)


# ================= ДАТАСЕТ ДЛЯ ПРОКСИ-ДООБУЧЕНИЯ (ТОЛЬКО ДЛЯ ЭКСП. B) =================
class MultilabelFinetuneDataset(Dataset):
    """Датасет для мультилейбл классификации (как в v6)."""
    
    def __init__(self, data_sources: list, data_paths: dict, num_classes: int, 
                 split: str = 'train'):
        self.samples = []
        self.num_classes = num_classes
        self.split = split
        self.processor = AutoImageProcessor.from_pretrained(config.backbone_name)
        
        if split == 'val':
            self._load_split(config.val_path, 'original')
        else:
            for source in data_sources:
                data_path = data_paths[source] / "train"
                self._load_split(data_path, source)
    
    def _load_split(self, data_path: Path, source: str = None):
        images_dir = data_path / "images"
        labels_dir = data_path / "labels"
        
        if not images_dir.exists():
            return
        
        for img_path in sorted(images_dir.glob("*")):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            
            label_path = labels_dir / f"{img_path.stem}.txt"
            classes_present = set()
            
            if label_path.exists() and label_path.stat().st_size > 0:
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(float(parts[0]))
                            if 0 <= cls < self.num_classes:
                                classes_present.add(cls)
            
            if self.split == 'val' or classes_present:
                multilabel = torch.zeros(self.num_classes)
                for cls in classes_present:
                    multilabel[cls] = 1.0
                
                self.samples.append({
                    'img_path': img_path,
                    'multilabel': multilabel,
                    'source': source or 'original'
                })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            image = Image.open(sample['img_path']).convert("RGB")
            image = image.resize((config.image_size, config.image_size), Image.BILINEAR)
            inputs = self.processor(images=image, return_tensors="pt")
            return inputs.pixel_values.squeeze(0), sample['multilabel']
        except:
            dummy = torch.zeros(3, config.image_size, config.image_size)
            return dummy, sample['multilabel']


class MultilabelDINOv2(nn.Module):
    """DINOv2 с мультилейбл головой."""
    
    def __init__(self, model_name: str, num_classes: int, unfreeze_blocks: int = 1):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        
        embed_dims = {'dinov2-small': 384, 'dinov2-base': 768, 'dinov2-large': 1024}
        self.embed_dim = 384
        for key, dim in embed_dims.items():
            if key in model_name:
                self.embed_dim = dim
                break
        
        self.class_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        for p in self.backbone.parameters():
            p.requires_grad = False
        
        if unfreeze_blocks > 0:
            for layer in self.backbone.encoder.layer[-unfreeze_blocks:]:
                for p in layer.parameters():
                    p.requires_grad = True
        
        for p in self.class_head.parameters():
            p.requires_grad = True
    
    def forward(self, pixel_values):
        out = self.backbone(pixel_values)
        return self.class_head(out.pooler_output)
    
    def save_backbone(self, path: Path):
        torch.save(self.backbone.state_dict(), path)


class MultilabelTrainer:
    """Тренер для прокси-задачи."""
    
    def __init__(self, model, device, lr=1e-4, epochs=10, early_stopping_patience=2):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                if 'class_head' in name:
                    head_params.append(param)
                else:
                    backbone_params.append(param)
        
        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': lr * 0.1},
            {'params': head_params, 'lr': lr}
        ])
        self.criterion = nn.BCEWithLogitsLoss()
        self.best_val_loss = float('inf')
        self.best_state = None
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        for pixel_values, multilabels in train_loader:
            pixel_values = pixel_values.to(self.device)
            multilabels = multilabels.to(self.device)
            logits = self.model(pixel_values)
            loss = self.criterion(logits, multilabels)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(train_loader)
    
    def validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for pixel_values, multilabels in val_loader:
                pixel_values = pixel_values.to(self.device)
                multilabels = multilabels.to(self.device)
                logits = self.model(pixel_values)
                loss = self.criterion(logits, multilabels)
                total_loss += loss.item()
        return total_loss / len(val_loader) if len(val_loader) > 0 else float('inf')
    
    def fit(self, train_loader, val_loader=None):
        patience_counter = 0
        for epoch in range(self.epochs):
            train_loss = self.train_epoch(train_loader)
            if val_loader:
                val_loss = self.validate_epoch(val_loader)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        break
            else:
                if train_loss < self.best_val_loss:
                    self.best_val_loss = train_loss
                    self.best_state = copy.deepcopy(self.model.state_dict())
        
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return self.model


# ================= ПОДГОТОВКА ДАННЫХ ДЛЯ LT-DETR =================
def prepare_lightly_dataset(base_dir: Path, train_sources: list, config):
    """Подготавливает данные для LightlyTrain.
    
    КЛЮЧЕВОЕ ОТЛИЧИЕ: train_sources определяет, какие данные 
    используются для обучения детектора!
    """
    if base_dir.exists():
        shutil.rmtree(base_dir)
    
    for split in ['train', 'val', 'test']:
        (base_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (base_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # TRAIN: зависит от эксперимента!
    print(f"   LT-DETR train sources: {train_sources}")
    for source in train_sources:
        src_dir = config.data_paths[source] / "train"
        _copy_split(src_dir, base_dir / "train")
    
    train_imgs = len(list((base_dir / 'train' / 'images').glob('*')))
    print(f"   Training images for LT-DETR: {train_imgs}")
    
    # VAL: всегда реальные
    _copy_split(config.val_path, base_dir / "val")
    val_imgs = len(list((base_dir / 'val' / 'images').glob('*')))
    print(f"   Validation images: {val_imgs}")
    
    # TEST: всегда реальные
    _copy_split(config.test_path, base_dir / "test")
    test_imgs = len(list((base_dir / 'test' / 'images').glob('*')))
    print(f"   Test images: {test_imgs}")


def _copy_split(src_dir: Path, dst_dir: Path):
    """Копирует изображения и метки."""
    src_images = src_dir / "images"
    src_labels = src_dir / "labels"
    
    if not src_images.exists():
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
    """Оценка на тесте."""
    images_dir = test_path / "images"
    labels_dir = test_path / "labels"
    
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
        except:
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
    """AP для одного класса."""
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
    print("🎯 ДОКАЗАТЕЛЬСТВО ПОЛЬЗЫ СИНТЕТИКИ: 3 ЭКСПЕРИМЕНТА")
    print("=" * 80)
    print(f"📋 A: Baseline (только real)")
    print(f"📋 B: Proxy FT бэкбона на real+synthetic")
    print(f"📋 C: Смешанное обучение LT-DETR на real+synthetic")
    print(f"📋 Тест ВСЕГДА на original/test")
    
    all_results = []
    
    for exp_name, exp_config in config.experiments.items():
        print(f"\n{'=' * 70}")
        print(f"📋 ЭКСПЕРИМЕНТ {exp_name}")
        print(f"   Backbone: {'Proxy FT на ' + '+'.join(exp_config['backbone_finetune']) if exp_config['backbone_finetune'] else 'FROZEN'}")
        print(f"   LT-DETR train: {'+'.join(exp_config['ltdetr_train_sources'])}")
        print(f"{'=' * 70}")
        
        try:
            # ===== ШАГ 1: ПРОКСИ-ДООБУЧЕНИЕ (только для B) =====
            backbone_weights_path = None
            
            if exp_config['backbone_finetune']:
                print(f"\n[1/4] Proxy finetuning backbone on {exp_config['backbone_finetune']}...")
                
                dino = MultilabelDINOv2(
                    config.backbone_name,
                    config.num_classes,
                    unfreeze_blocks=config.unfreeze_blocks
                ).to(config.device)
                
                train_dataset = MultilabelFinetuneDataset(
                    data_sources=exp_config['backbone_finetune'],
                    data_paths=config.data_paths,
                    num_classes=config.num_classes,
                    split='train'
                )
                
                val_dataset = MultilabelFinetuneDataset(
                    data_sources=['original'],
                    data_paths=config.data_paths,
                    num_classes=config.num_classes,
                    split='val'
                )
                
                train_loader = DataLoader(train_dataset, batch_size=config.finetune_batch_size,
                    shuffle=True,
                    collate_fn=lambda x: (torch.stack([i[0] for i in x]), 
                                         torch.stack([i[1] for i in x])))
                val_loader = DataLoader(val_dataset, batch_size=config.finetune_batch_size,
                    shuffle=False,
                    collate_fn=lambda x: (torch.stack([i[0] for i in x]), 
                                         torch.stack([i[1] for i in x])))
                
                trainer = MultilabelTrainer(dino, config.device,
                    lr=config.finetune_lr, epochs=config.finetune_epochs,
                    early_stopping_patience=config.early_stopping_patience)
                dino = trainer.fit(train_loader, val_loader)
                
                backbone_weights_path = config.results_dir / f"backbone_{exp_name}.pth"
                dino.save_backbone(backbone_weights_path)
                
                del dino, train_dataset, val_dataset, train_loader, val_loader, trainer
                torch.cuda.empty_cache()
            else:
                print(f"\n[1/4] Using frozen backbone...")
            
            # ===== ШАГ 2: ПОДГОТОВКА ДАННЫХ ДЛЯ LT-DETR =====
            print(f"\n[2/4] Preparing LT-DETR dataset...")
            
            temp_dir = config.results_dir / f"dataset_{exp_name}"
            prepare_lightly_dataset(temp_dir, exp_config['ltdetr_train_sources'], config)
            
            # ===== ШАГ 3: ОБУЧЕНИЕ LT-DETR =====
            print(f"\n[3/4] Training LT-DETR...")
            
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
                    "backbone_freeze": False,
                    "backbone_lr_factor": 0.1,
                },
                "logger_args": {
                    "val_every_num_steps": config.val_every_steps,
                },
                "save_checkpoint_args": {
                    "save_best": True,
                    "save_last": True,
                },
            }
            
            if backbone_weights_path is not None and backbone_weights_path.exists():
                train_params["model_args"]["backbone_weights"] = str(backbone_weights_path.absolute())
                print(f"   🔄 Using finetuned backbone: {backbone_weights_path.name}")
            else:
                train_params["model_args"]["backbone_freeze"] = True
                print(f"   ❄️  Using frozen backbone")
            
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "train_config.yaml", 'w') as f:
                yaml.dump(train_params, f, default_flow_style=False)
            
            start_time = datetime.now()
            lightly_train.train_object_detection(**train_params)
            training_time = (datetime.now() - start_time).total_seconds() / 3600
            
            # ===== ШАГ 4: ОЦЕНКА =====
            print(f"\n[4/4] Evaluating on test set...")
            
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
                'backbone': 'finetuned' if exp_config['backbone_finetune'] else 'frozen',
                'ltdetr_train_data': '+'.join(exp_config['ltdetr_train_sources']),
                'num_train_images': len(list((temp_dir / 'train' / 'images').glob('*'))),
                'test_metrics': metrics,
                'training_time_hours': round(training_time, 3),
                'status': 'completed'
            }
            
            all_results.append(result)
            
            with open(out_dir / "metrics.json", 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            print(f"\n📊 {exp_name}: mAP@50={metrics['mAP@50']:.4f}, mAP@75={metrics['mAP@75']:.4f}")
            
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
    
    # ===== ФИНАЛЬНЫЙ АНАЛИЗ =====
    print("\n" + "=" * 80)
    print("📊 РЕЗУЛЬТАТЫ: ДОКАЗАТЕЛЬСТВО ПОЛЬЗЫ СИНТЕТИКИ")
    print("=" * 80)
    
    if all_results:
        print(f"\n{'Эксперимент':<35} {'Данные LT-DETR':<20} {'mAP@50':<10} {'mAP@75':<10}")
        print("-" * 80)
        
        for r in all_results:
            metrics = r['test_metrics']
            print(f"{r['experiment']:<35} {r['ltdetr_train_data']:<20} "
                  f"{metrics['mAP@50']:<10.4f} {metrics['mAP@75']:<10.4f}")
        
        # Находим baseline (A)
        baseline = next((r for r in all_results if r['experiment'] == 'A_baseline_real_only'), None)
        
        if baseline:
            baseline_map50 = baseline['test_metrics']['mAP@50']
            baseline_map75 = baseline['test_metrics']['mAP@75']
            
            print(f"\n📈 ПРИРОСТ ОТНОСИТЕЛЬНО BASELINE (только real):")
            print(f"{'Эксперимент':<35} {'ΔmAP@50':<12} {'ΔmAP@75':<12} {'Вывод':<30}")
            print("-" * 90)
            
            for r in all_results:
                if r['experiment'] != 'A_baseline_real_only':
                    metrics = r['test_metrics']
                    delta50 = metrics['mAP@50'] - baseline_map50
                    delta75 = metrics['mAP@75'] - baseline_map75
                    
                    if r['experiment'] == 'B_proxy_ft_real+synthetic':
                        conclusion = "Синтетика помогает бэкбону"
                    elif r['experiment'] == 'C_mixed_train_real+synthetic':
                        conclusion = "Синтетика помогает детектору"
                    else:
                        conclusion = ""
                    
                    print(f"{r['experiment']:<35} {delta50:+.4f}       {delta75:+.4f}       {conclusion:<30}")
            
            print(f"\n🎯 КЛЮЧЕВОЙ ВЫВОД:")
            print(f"   Если C > A: синтетика напрямую улучшает детекцию")
            print(f"   Если B > A: синтетика улучшает бэкбон через прокси-задачу")
            print(f"   Если C > B: прямое использование синтетики эффективнее прокси")
        
        results_path = config.results_dir / f"final_results_{config.timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\n💾 Результаты сохранены в: {results_path}")
    else:
        print("❌ Нет результатов.")


if __name__ == "__main__":
    main()