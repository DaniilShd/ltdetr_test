#!/usr/bin/env python3
"""
================================================================================
МАГИСТЕРСКАЯ ДИССЕРТАЦИЯ: ДООБУЧЕНИЕ DINOv2 БЭКБОНА ДЛЯ LT-DETR
(ШТАТНЫЙ МЕХАНИЗМ BACKBONE_WEIGHTS В LIGHTLYTRAIN)
================================================================================

КЛЮЧЕВОЕ ИЗМЕНЕНИЕ: Используем train_params["model_args"]["backbone_weights"]
для загрузки дообученного бэкбона напрямую в LightlyTrain.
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
from typing import Dict, List, Tuple, Optional
from torchvision.ops import box_iou
warnings.filterwarnings('ignore')

import lightly_train
from config import config as main_config

# ================= CONFIG =================
class Config:
    """Конфигурация эксперимента."""
    
    backbone_name = 'facebook/dinov2-small'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = 224
    
    finetune_epochs = 3
    finetune_lr = 1e-4
    finetune_batch_size = 16
    unfreeze_blocks = 1
    early_stopping_patience = 2
    
    max_steps = 3000
    val_every_steps = 500
    
    data_paths = {
        'original': Path("./data/original"),
        'augmented': Path("./data/augmented"),
        'synthetic': Path("./data/synthetic_v1"),
    }
    
    num_classes = 4
    class_names = {
        0: "defect_type_1",
        1: "defect_type_2",
        2: "defect_type_3",
        3: "defect_type_4"
    }
    
    finetune_strategies = {
        'frozen': [],
        'original': ['original'],
        'synthetic': ['synthetic'],
        'augmented': ['augmented'],
        'original+synthetic': ['original', 'synthetic'],
        'original+augmented': ['original', 'augmented'],
        'all_mixed': ['original', 'augmented', 'synthetic'],
    }
    
    seed = 42
    results_dir = Path("./finetune_backbone_results")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

config = Config()
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)

config.results_dir.mkdir(exist_ok=True)


# ================= ДАТАСЕТ ДЛЯ МУЛЬТИЛЕЙБЛ КЛАССИФИКАЦИИ =================
class MultilabelFinetuneDataset(Dataset):
    """Датасет для мультилейбл классификации бэкбона."""
    
    def __init__(self, data_sources: list, data_paths: dict, num_classes: int):
        self.samples = []
        self.num_classes = num_classes
        self.processor = AutoImageProcessor.from_pretrained(config.backbone_name)
        
        for source in data_sources:
            data_path = data_paths[source]
            images_dir = Path(data_path) / "train" / "images"
            labels_dir = Path(data_path) / "train" / "labels"
            
            if not images_dir.exists():
                print(f"⚠️  {images_dir} not found, skipping {source}")
                continue
            
            count = 0
            for img_path in sorted(images_dir.glob("*")):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    label_path = labels_dir / f"{img_path.stem}.txt"
                    
                    classes_present = set()
                    if label_path.exists() and label_path.stat().st_size > 0:
                        with open(label_path) as f:
                            for line in f:
                                parts = line.strip().split()
                                if len(parts) >= 5:
                                    cls = int(float(parts[0]))
                                    classes_present.add(cls)
                    
                    if classes_present:
                        multilabel = torch.zeros(num_classes)
                        for cls in classes_present:
                            multilabel[cls] = 1.0
                        
                        self.samples.append({
                            'img_path': img_path,
                            'multilabel': multilabel,
                            'num_objects': len(classes_present),
                            'source': source
                        })
                        count += 1
            
            print(f"   {source}: {count} images with labels")
        
        print(f"   Total: {len(self.samples)} images")
        self._print_statistics()
    
    def split_validation(self, val_ratio: float = 0.1, seed: int = 42):
        """Разделяет датасет на train и val."""
        random.seed(seed)
        indices = list(range(len(self.samples)))
        random.shuffle(indices)
        
        val_size = int(len(indices) * val_ratio)
        val_indices = set(indices[:val_size])
        
        train_dataset = copy.copy(self)
        train_dataset.samples = [s for i, s in enumerate(self.samples) if i not in val_indices]
        
        val_dataset = copy.copy(self)
        val_dataset.samples = [s for i, s in enumerate(self.samples) if i in val_indices]
        
        print(f"   Split: {len(train_dataset.samples)} train / {len(val_dataset.samples)} val")
        return train_dataset, val_dataset
    
    def _print_statistics(self):
        class_counts = torch.zeros(self.num_classes)
        for sample in self.samples:
            class_counts += sample['multilabel']
        
        print(f"   Class distribution:")
        for i in range(self.num_classes):
            print(f"      Class {i}: {int(class_counts[i])} images "
                  f"({class_counts[i]/len(self.samples)*100:.1f}%)")
        
        multi = sum(1 for s in self.samples if s['num_objects'] > 1)
        print(f"   Images with multiple classes: {multi} ({multi/len(self.samples)*100:.1f}%)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            image = Image.open(sample['img_path']).convert("RGB")
            image = image.resize((config.image_size, config.image_size), Image.BILINEAR)
            inputs = self.processor(images=image, return_tensors="pt")
            return inputs.pixel_values.squeeze(0), sample['multilabel']
        except Exception as e:
            print(f"⚠️  Error loading {sample['img_path']}: {e}")
            dummy = torch.zeros(3, config.image_size, config.image_size)
            return dummy, sample['multilabel']


# ================= DINOv2 С МУЛЬТИЛЕЙБЛ ГОЛОВОЙ =================
class MultilabelDINOv2(nn.Module):
    """DINOv2 с мультилейбл классификационной головой."""
    
    def __init__(self, model_name: str, num_classes: int, unfreeze_blocks: int = 1):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        
        embed_dims = {'dinov2-small': 384, 'dinov2-base': 768, 'dinov2-large': 1024}
        self.embed_dim = 384
        for key, dim in embed_dims.items():
            if key in model_name:
                self.embed_dim = dim
                break
        
        # Упрощённая голова для борьбы с переобучением
        self.class_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Замораживаем весь бэкбон
        for p in self.backbone.parameters():
            p.requires_grad = False
        
        # Размораживаем только последние unfreeze_blocks слоёв
        if unfreeze_blocks > 0:
            for layer in self.backbone.encoder.layer[-unfreeze_blocks:]:
                for p in layer.parameters():
                    p.requires_grad = True
        
        # Голова всегда обучается
        for p in self.class_head.parameters():
            p.requires_grad = True
        
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"   Params: {total:,} total | {trainable:,} trainable ({trainable/total*100:.1f}%)")
    
    def forward(self, pixel_values):
        out = self.backbone(pixel_values)
        features = out.pooler_output
        return self.class_head(features)
    
    def save_backbone(self, path: Path):
        """Сохраняет ТОЛЬКО бэкбон для LightlyTrain."""
        torch.save(self.backbone.state_dict(), path)
        print(f"   ✓ Backbone saved to: {path}")


# ================= ТРЕНЕР МУЛЬТИЛЕЙБЛ =================
class MultilabelTrainer:
    """Тренер для мультилейбл классификации с валидацией и early stopping."""
    
    def __init__(self, model, device, lr=1e-4, epochs=10, early_stopping_patience=2):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        
        # Разделяем параметры бэкбона и головы для разных learning rate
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
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs
        )
        
        self.criterion = nn.BCEWithLogitsLoss()
        self.train_history = []
        self.best_val_loss = float('inf')
        self.best_state = None
    
    def train_epoch(self, train_loader, epoch):
        """Одна эпоха обучения."""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"   Epoch {epoch+1}/{self.epochs}")
        for pixel_values, multilabels in pbar:
            pixel_values = pixel_values.to(self.device)
            multilabels = multilabels.to(self.device)
            
            logits = self.model(pixel_values)
            loss = self.criterion(logits, multilabels)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                exact_match = (preds == multilabels).all(dim=1).float().mean()
                per_class_acc = (preds == multilabels).float().mean()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'exact': f'{exact_match:.3f}',
                'acc': f'{per_class_acc:.3f}'
            })
        
        self.scheduler.step()
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate_epoch(self, val_loader):
        """Валидация модели."""
        self.model.eval()
        total_loss = 0
        total_exact = 0
        total_acc = 0
        num_batches = 0
        
        with torch.no_grad():
            for pixel_values, multilabels in val_loader:
                pixel_values = pixel_values.to(self.device)
                multilabels = multilabels.to(self.device)
                
                logits = self.model(pixel_values)
                loss = self.criterion(logits, multilabels)
                
                total_loss += loss.item()
                
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                exact_match = (preds == multilabels).all(dim=1).float().mean()
                per_class_acc = (preds == multilabels).float().mean()
                
                total_exact += exact_match.item()
                total_acc += per_class_acc.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_exact = total_exact / num_batches
        avg_acc = total_acc / num_batches
        
        return {
            'val_loss': avg_loss,
            'val_exact': avg_exact,
            'val_acc': avg_acc
        }
    
    def fit(self, train_loader, val_loader=None):
        """Обучение с валидацией и сохранением лучшей модели."""
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Тренировочная эпоха
            train_loss = self.train_epoch(train_loader, epoch)
            metrics = {'epoch': epoch + 1, 'train_loss': train_loss}
            
            # Валидация
            if val_loader:
                val_metrics = self.validate_epoch(val_loader)
                metrics.update(val_metrics)
                
                # Проверяем, улучшилась ли модель
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    print(f"   ✓ New best model! val_loss: {val_metrics['val_loss']:.4f} "
                          f"(exact: {val_metrics['val_exact']:.3f}, acc: {val_metrics['val_acc']:.3f})")
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        print(f"   ⏹ Early stopping at epoch {epoch+1}")
                        break
                
                print(f"   Train loss: {train_loss:.4f} | "
                      f"Val loss: {val_metrics['val_loss']:.4f} | "
                      f"Val exact: {val_metrics['val_exact']:.3f} | "
                      f"Val acc: {val_metrics['val_acc']:.3f}")
            else:
                # Без валидации сохраняем по train_loss
                if train_loss < self.best_val_loss:
                    self.best_val_loss = train_loss
                    self.best_state = copy.deepcopy(self.model.state_dict())
                    print(f"   ✓ New best model! train_loss: {train_loss:.4f}")
            
            self.train_history.append(metrics)
        
        # Загружаем лучшую модель
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            print(f"   ✓ Loaded best model (val_loss: {self.best_val_loss:.4f})")
        
        return self.model, self.train_history


# ================= ФУНКЦИИ ДЛЯ LIGHTLYTRAIN =================
def create_data_yaml(dataset_path: Path, output_path: Path, num_classes: int, class_names: dict):
    """Создаёт data.yaml для LightlyTrain."""
    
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


def prepare_dataset_directories(base_dir: Path, train_sources: list, config):
    """Подготавливает структуру директорий с данными."""
    
    if base_dir.exists():
        shutil.rmtree(base_dir)
    
    for split in ['train', 'val', 'test']:
        (base_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (base_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # Тренировочные данные
    for source in train_sources:
        src_images = config.data_paths[source] / "train" / "images"
        src_labels = config.data_paths[source] / "train" / "labels"
        
        if src_images.exists():
            for img_file in src_images.glob("*"):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    shutil.copy2(img_file, base_dir / "train" / "images" / img_file.name)
        
        if src_labels.exists():
            for lbl_file in src_labels.glob("*.txt"):
                if list((base_dir / "train" / "images").glob(f"{lbl_file.stem}.*")):
                    shutil.copy2(lbl_file, base_dir / "train" / "labels" / lbl_file.name)
    
    train_imgs = len(list((base_dir/'train'/'images').glob('*')))
    print(f"   Training: {train_imgs} images")
    
    # Валидационные данные
    val_src = main_config.real_val_path
    for img_file in (val_src / "images").glob("*"):
        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            shutil.copy2(img_file, base_dir / "val" / "images" / img_file.name)
    for lbl_file in (val_src / "labels").glob("*.txt"):
        shutil.copy2(lbl_file, base_dir / "val" / "labels" / lbl_file.name)
    
    val_imgs = len(list((base_dir/'val'/'images').glob('*')))
    print(f"   Validation: {val_imgs} images")
    
    # Тестовые данные
    test_src = main_config.test_path
    for img_file in (test_src / "images").glob("*"):
        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            shutil.copy2(img_file, base_dir / "test" / "images" / img_file.name)
    for lbl_file in (test_src / "labels").glob("*.txt"):
        shutil.copy2(lbl_file, base_dir / "test" / "labels" / lbl_file.name)
    
    test_imgs = len(list((base_dir/'test'/'images').glob('*')))
    print(f"   Test: {test_imgs} images")


def evaluate_lightly_model(model, test_path: Path, conf_threshold: float = 0.25):
    """Оценка модели LightlyTrain."""
    
    images_dir = test_path / "images"
    labels_dir = test_path / "labels"
    
    if not images_dir.exists():
        print(f"❌ Images dir not found: {images_dir}")
        return {'mAP@50': 0.0, 'mAP@75': 0.0}
    
    all_preds = []
    all_gts = []
    
    image_files = sorted([f for f in images_dir.glob("*") 
                         if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    model.eval()
    
    for img_path in tqdm(image_files, desc="   Evaluating"):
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
            
            if len(bboxes) > 0:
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
                        if len(parts) < 5: continue
                        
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
    
    print(f"   Predictions: {len(all_preds)}, GT: {len(all_gts)}")
    
    if len(all_preds) == 0 or len(all_gts) == 0:
        return {'mAP@50': 0.0, 'mAP@75': 0.0}
    
    iou_thresholds = [0.5, 0.75]
    per_class_ap = {iou_thr: [] for iou_thr in iou_thresholds}
    
    for iou_threshold in iou_thresholds:
        for cls in range(config.num_classes):
            cls_preds = [p for p in all_preds if p['class'] == cls]
            cls_gts = [g for g in all_gts if g['class'] == cls]
            
            if len(cls_gts) == 0 or len(cls_preds) == 0:
                per_class_ap[iou_threshold].append(0.0)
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
            
            ap = 0.0
            for t in np.linspace(0, 1, 101):
                if np.any(recalls >= t):
                    ap += np.max(precisions[recalls >= t]) / 101.0
            
            per_class_ap[iou_threshold].append(ap)
    
    return {
        'mAP@50': float(np.mean(per_class_ap[0.5])),
        'mAP@75': float(np.mean(per_class_ap[0.75]))
    }


# ================= MAIN =================
def main():
    print("=" * 80)
    print("🔬 ДООБУЧЕНИЕ БЭКБОНА ЧЕРЕЗ BACKBONE_WEIGHTS В LIGHTLYTRAIN")
    print("=" * 80)
    print(f"📋 Backbone: {config.backbone_name}")
    print(f"📋 Device: {config.device}")
    print(f"📋 Strategies: {list(config.finetune_strategies.keys())}")
    
    all_results = []
    
    for strategy_name, data_sources in config.finetune_strategies.items():
        print(f"\n{'=' * 60}")
        print(f"📋 Strategy: {strategy_name}")
        print(f"   Data: {data_sources if data_sources else 'none (frozen)'}")
        print(f"{'=' * 60}")
        
        try:
            # ===== ШАГ 1: ДООБУЧЕНИЕ БЭКБОНА =====
            backbone_weights_path = None
            finetune_history = []
            
            if strategy_name != 'frozen' and data_sources:
                print("\n1. Finetuning backbone (multilabel)...")
                
                dino = MultilabelDINOv2(
                    config.backbone_name,
                    config.num_classes,
                    unfreeze_blocks=config.unfreeze_blocks
                ).to(config.device)
                
                finetune_dataset = MultilabelFinetuneDataset(
                    data_sources, config.data_paths, config.num_classes
                )
                train_dataset, val_dataset = finetune_dataset.split_validation(val_ratio=0.1)
                
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=config.finetune_batch_size,
                    shuffle=True,
                    collate_fn=lambda x: (
                        torch.stack([i[0] for i in x]),
                        torch.stack([i[1] for i in x])
                    )
                )
                val_loader = DataLoader(
                    val_dataset,
                    batch_size=config.finetune_batch_size,
                    shuffle=False,
                    collate_fn=lambda x: (
                        torch.stack([i[0] for i in x]),
                        torch.stack([i[1] for i in x])
                    )
                )
                
                trainer = MultilabelTrainer(
                    dino, config.device,
                    lr=config.finetune_lr,
                    epochs=config.finetune_epochs,
                    early_stopping_patience=config.early_stopping_patience
                )
                
                dino, finetune_history = trainer.fit(train_loader, val_loader)
                
                # Сохраняем бэкбон для LightlyTrain
                backbone_weights_path = config.results_dir / f"backbone_{strategy_name}.pth"
                dino.save_backbone(backbone_weights_path)
                
                del dino
                torch.cuda.empty_cache()
            else:
                print("\n1. Using frozen backbone (no finetuning)...")
            
            # ===== ШАГ 2: ПОДГОТОВКА ДАННЫХ =====
            print(f"\n2. Preparing dataset...")
            
            train_sources = data_sources if data_sources else ['original']
            temp_dir = config.results_dir / f"dataset_{strategy_name}"
            prepare_dataset_directories(temp_dir, train_sources, config)
            
            # ===== ШАГ 3: ОБУЧЕНИЕ LT-DETR =====
            print(f"\n3. Training LT-DETR...")
            
            out_dir = config.results_dir / f"ltdetr_{strategy_name}"
            data_yaml_path = out_dir / "data.yaml"
            create_data_yaml(temp_dir, data_yaml_path, config.num_classes, config.class_names)
            
            precision = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "16-mixed"
            
            # Базовые параметры
            train_params = {
                "out": str(out_dir.absolute()),
                "model": main_config.model_name,
                "data": str(data_yaml_path.absolute()),
                "seed": config.seed,
                "precision": precision,
                "steps": config.max_steps,
                "overwrite": True,
                "batch_size": 8,
                "model_args": {
                    "lr": 0.0001,
                    "backbone_freeze": False,  # Разрешаем дообучение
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
            
            # ЕСЛИ ЕСТЬ ДООБУЧЕННЫЙ БЭКБОН — ЗАГРУЖАЕМ ЕГО
            if backbone_weights_path is not None and backbone_weights_path.exists():
                train_params["model_args"]["backbone_weights"] = str(backbone_weights_path.absolute())
                print(f"   🔄 Using finetuned backbone: {backbone_weights_path}")
            else:
                print(f"   ❄️  Using standard frozen backbone")
                train_params["model_args"]["backbone_freeze"] = True
            
            # Сохраняем конфиг
            with open(out_dir / "train_config.yaml", 'w') as f:
                yaml.dump(train_params, f, default_flow_style=False)
            
            # ЗАПУСК ОБУЧЕНИЯ
            start_time = datetime.now()
            lightly_train.train_object_detection(**train_params)
            training_time = (datetime.now() - start_time).total_seconds() / 3600
            
            # ===== ШАГ 4: ЗАГРУЗКА И ОЦЕНКА =====
            print(f"\n4. Loading and evaluating model...")
            
            best_model_path = None
            for p in [out_dir / "exported_models" / "exported_best.pt",
                       out_dir / "exported_models" / "exported_last.pt"]:
                if p.exists():
                    best_model_path = p
                    break
            
            if best_model_path is None:
                raise FileNotFoundError("No model found")
            
            model = lightly_train.load_model(str(best_model_path))
            
            print("📊 Evaluating on test set...")
            metrics = evaluate_lightly_model(model, temp_dir / "test")
            
            # ===== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ =====
            result = {
                'strategy': strategy_name,
                'data_sources': data_sources,
                'backbone_finetuned': strategy_name != 'frozen',
                'backbone_weights_used': backbone_weights_path is not None,
                'test_metrics': metrics,
                'training_time_hours': round(training_time, 3),
                'finetune_history': finetune_history,
                'model_path': str(best_model_path),
                'timestamp': datetime.now().isoformat(),
                'status': 'completed'
            }
            
            all_results.append(result)
            
            with open(out_dir / "metrics.json", 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            print(f"\n   📊 {strategy_name}:")
            print(f"      mAP@50: {metrics.get('mAP@50', 0):.4f}")
            print(f"      mAP@75: {metrics.get('mAP@75', 0):.4f}")
            print(f"      Backbone: {'finetuned' if result['backbone_weights_used'] else 'frozen'}")
            
            del model
            torch.cuda.empty_cache()
            shutil.rmtree(temp_dir, ignore_errors=True)
            
        except Exception as e:
            print(f"\n   ❌ Error in {strategy_name}: {e}")
            traceback.print_exc()
            try:
                torch.cuda.empty_cache()
                shutil.rmtree(temp_dir, ignore_errors=True)
            except:
                pass
            continue
    
    # ===== ФИНАЛ =====
    print("\n" + "=" * 80)
    print("📊 FINAL RESULTS")
    print("=" * 80)
    
    if all_results:
        print(f"\n{'Strategy':<25} {'Backbone':<12} {'mAP@50':<10} {'mAP@75':<10} {'Time(h)':<10}")
        print("-" * 70)
        
        for r in all_results:
            metrics = r.get('test_metrics', {})
            backbone = "finetuned" if r.get('backbone_weights_used') else "frozen"
            print(f"{r['strategy']:<25} {backbone:<12} "
                  f"{metrics.get('mAP@50', 0):<10.4f} {metrics.get('mAP@75', 0):<10.4f} "
                  f"{r.get('training_time_hours', 0):<10.2f}")
        
        results_path = config.results_dir / f"final_results_{config.timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\n💾 Results saved to {results_path}")
        
        # Сравнение с frozen baseline
        frozen = next((r for r in all_results if r['strategy'] == 'frozen'), None)
        if frozen:
            frozen_map = frozen.get('test_metrics', {}).get('mAP@50', 0)
            for r in all_results:
                if r['strategy'] != 'frozen':
                    delta = r.get('test_metrics', {}).get('mAP@50', 0) - frozen_map
                    print(f"   {r['strategy']}: ΔmAP@50 = {delta:+.4f} vs frozen")
    else:
        print("❌ No results to show")


if __name__ == "__main__":
    main()