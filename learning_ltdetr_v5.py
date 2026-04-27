#!/usr/bin/env python3
"""
================================================================================
МАГИСТЕРСКАЯ ДИССЕРТАЦИЯ: ДООБУЧЕНИЕ DINOv2 БЭКБОНА ДЛЯ LT-DETR
(ШТАТНЫЙ МЕХАНИЗМ BACKBONE_WEIGHTS В LIGHTLYTRAIN)
================================================================================

СТРУКТУРА ДАННЫХ:
  data/
  ├── original/
  │   ├── train/images + labels/   ← 1283 реальных изображений
  │   ├── val/images + labels/     ← ТОЛЬКО реальные (для валидации)
  │   └── test/images + labels/    ← ТОЛЬКО реальные (для тестирования)
  ├── augmented/
  │   └── train/images + labels/   ← 3849 аугментированных (только train)
  └── synthetic/
      └── train/images + labels/   ← 3849 синтетических (только train)

ПРАВИЛО: val и test ВСЕГДА из original, независимо от стратегии обучения.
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
    
    # Параметры дообучения бэкбона
    finetune_epochs = 3
    finetune_lr = 1e-4
    finetune_batch_size = 16
    unfreeze_blocks = 1
    early_stopping_patience = 2
    
    # Параметры обучения LT-DETR
    max_steps = 3000
    val_every_steps = 500
    
    # Пути к данным
    data_paths = {
        'original': Path("./data/original"),
        'augmented': Path("./data/augmented"),
        'synthetic': Path("./data/synthetic_v4"),
    }
    
    # Фиксированные пути для валидации и теста (ВСЕГДА реальные данные)
    val_path = Path("./data/original/val")    # Только реальные данные
    test_path = Path("./data/original/test")   # Только реальные данные
    
    # Параметры балансировки
    balance_train_sources = True       # Уравнивать ли количество данных из разных источников
    max_samples_per_source = 1283      # Лимит = количеству оригинальных данных
    
    num_classes = 4
    class_names = {
        0: "defect_type_1",
        1: "defect_type_2",
        2: "defect_type_3",
        3: "defect_type_4"
    }
    
    # Стратегии дообучения (какие данные использовать для train бэкбона)
    finetune_strategies = {
    'frozen': [],
    'original': ['original'],
    'synthetic': ['synthetic'],
    'augmented': ['augmented'],
    'original+synthetic': ['original', 'synthetic'],
    'original+augmented': ['original', 'augmented'],
    'original+augmented+synthetic': ['original', 'augmented', 'synthetic'],  # ← ДОБАВИТЬ
    'all_mixed': ['original', 'augmented', 'synthetic'],
}
    
    seed = 42
    results_dir = Path("./finetune_backbone_results")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

config = Config()

# Установка seed
random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)

config.results_dir.mkdir(exist_ok=True)


# ================= ДАТАСЕТ ДЛЯ МУЛЬТИЛЕЙБЛ КЛАССИФИКАЦИИ =================
class MultilabelFinetuneDataset(Dataset):
    """
    Датасет для мультилейбл классификации бэкбона.
    
    Для train: загружает данные из указанных источников (original/augmented/synthetic)
    Для val: ВСЕГДА загружает из data/original/val
    """
    
    def __init__(self, data_sources: list, data_paths: dict, num_classes: int, 
                 split: str = 'train', max_samples_per_source: int = None):
        """
        Args:
            data_sources: список источников (только для train)
            data_paths: словарь путей к данным
            num_classes: количество классов
            split: 'train' или 'val'
            max_samples_per_source: макс. число сэмплов из одного источника
        """
        self.samples = []
        self.num_classes = num_classes
        self.split = split
        self.processor = AutoImageProcessor.from_pretrained(config.backbone_name)
        
        # Для валидации ВСЕГДА используем только реальные данные
        if split == 'val':
            self._load_split(config.val_path)
        else:
            # Для тренировки загружаем из указанных источников
            for source in data_sources:
                data_path = data_paths[source] / "train"
                self._load_split(data_path, source)
            
            # Балансировка между источниками
            if max_samples_per_source and len(data_sources) > 1:
                self._balance_sources(max_samples_per_source)
                self._balance_classes()
        
        print(f"   [{split}] Loaded {len(self.samples)} images")
        if len(self.samples) > 0:
            self._print_statistics()

    def _balance_classes(self, target_count: int = None):
        """Балансирует классы: каждому классу — равное количество изображений."""
        if target_count is None:
            # Минимальное количество среди всех классов
            class_counts = torch.zeros(self.num_classes)
            for s in self.samples:
                class_counts += s['multilabel']
            target_count = int(class_counts.min().item())
        
        # Для каждого класса отбираем изображения, где он присутствует
        balanced_indices = set()
        for cls in range(self.num_classes):
            cls_samples = [(i, s) for i, s in enumerate(self.samples) 
                        if s['multilabel'][cls] == 1]
            if len(cls_samples) > target_count:
                cls_samples = random.sample(cls_samples, target_count)
            balanced_indices.update(i for i, _ in cls_samples)
        
        self.samples = [s for i, s in enumerate(self.samples) if i in balanced_indices]
        random.shuffle(self.samples)
    
    def _load_split(self, data_path: Path, source: str = None):
        """Загружает изображения и метки из указанной директории."""
        images_dir = data_path / "images"
        labels_dir = data_path / "labels"
        
        if not images_dir.exists():
            print(f"⚠️  {images_dir} not found, skipping")
            return
        
        count = 0
        for img_path in sorted(images_dir.glob("*")):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            
            label_path = labels_dir / f"{img_path.stem}.txt"
            
            # Извлекаем классы
            classes_present = set()
            if label_path.exists() and label_path.stat().st_size > 0:
                with open(label_path) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = int(float(parts[0]))
                            if 0 <= cls < self.num_classes:
                                classes_present.add(cls)
            
            # Для val берём все изображения, для train — только с объектами
            if self.split == 'val' or classes_present:
                multilabel = torch.zeros(self.num_classes)
                for cls in classes_present:
                    multilabel[cls] = 1.0
                
                self.samples.append({
                    'img_path': img_path,
                    'multilabel': multilabel,
                    'num_objects': len(classes_present),
                    'source': source or 'original'
                })
                count += 1
        
        source_str = f"{source}/" if source else ""
        print(f"   {source_str}{data_path.name}: {count} images")
    
    def _balance_sources(self, max_per_source: int):
        """Ограничивает количество сэмплов из каждого источника."""
        source_samples = defaultdict(list)
        for s in self.samples:
            source_samples[s['source']].append(s)
        
        balanced = []
        for source, samples in source_samples.items():
            if len(samples) > max_per_source:
                print(f"   Balancing {source}: {len(samples)} → {max_per_source}")
                samples = random.sample(samples, max_per_source)
            balanced.extend(samples)
        
        self.samples = balanced
    
    def _print_statistics(self):
        """Выводит статистику датасета."""
        if len(self.samples) == 0:
            return
        
        # Распределение по источникам
        source_counts = defaultdict(int)
        for s in self.samples:
            source_counts[s['source']] += 1
        
        if len(source_counts) > 1:
            print(f"   Sources: {dict(source_counts)}")
        
        # Распределение классов
        class_counts = torch.zeros(self.num_classes)
        for sample in self.samples:
            class_counts += sample['multilabel']
        
        print(f"   Classes: ", end="")
        for i in range(self.num_classes):
            print(f"cls{i}:{int(class_counts[i])} ", end="")
        print()
        
        multi = sum(1 for s in self.samples if s['num_objects'] > 1)
        print(f"   Multi-class images: {multi} ({multi/len(self.samples)*100:.1f}%)")
    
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
        
        self.class_head = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        # Замораживаем весь бэкбон
        for p in self.backbone.parameters():
            p.requires_grad = False
        
        # Размораживаем последние unfreeze_blocks слоёв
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
        
        # Разные learning rate для бэкбона и головы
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
        total_exact = 0
        total_acc = 0
        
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
                total_exact += exact_match.item()
                total_acc += per_class_acc.item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'exact': f'{exact_match:.3f}',
                'acc': f'{per_class_acc:.3f}'
            })
        
        self.scheduler.step()
        n = len(train_loader)
        return total_loss / n, total_exact / n, total_acc / n
    
    def validate_epoch(self, val_loader):
        """Валидация на реальных данных."""
        self.model.eval()
        total_loss = 0
        total_exact = 0
        total_acc = 0
        per_class_correct = defaultdict(int)
        per_class_total = defaultdict(int)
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
                
                # Per-class accuracy
                for cls in range(config.num_classes):
                    per_class_correct[cls] += (preds[:, cls] == multilabels[:, cls]).sum().item()
                    per_class_total[cls] += len(multilabels)
                
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_exact = total_exact / num_batches
        avg_acc = total_acc / num_batches
        
        per_class_acc_dict = {}
        for cls in range(config.num_classes):
            if per_class_total[cls] > 0:
                per_class_acc_dict[f'cls{cls}_acc'] = per_class_correct[cls] / per_class_total[cls]
        
        return {
            'val_loss': avg_loss,
            'val_exact': avg_exact,
            'val_acc': avg_acc,
            **per_class_acc_dict
        }
    
    def fit(self, train_loader, val_loader=None):
        """Полный цикл обучения."""
        patience_counter = 0
        
        for epoch in range(self.epochs):
            train_loss, train_exact, train_acc = self.train_epoch(train_loader, epoch)
            
            metrics = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_exact': train_exact,
                'train_acc': train_acc
            }
            
            if val_loader:
                val_metrics = self.validate_epoch(val_loader)
                metrics.update(val_metrics)
                
                # Early stopping на реальных данных
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.best_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                    print(f"   ✓ Best model! val_loss={val_metrics['val_loss']:.4f}, "
                          f"val_acc={val_metrics['val_acc']:.3f}")
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        print(f"   ⏹ Early stopping at epoch {epoch+1}")
                        break
                
                print(f"   Train: loss={train_loss:.4f} acc={train_acc:.3f} | "
                      f"Val: loss={val_metrics['val_loss']:.4f} acc={val_metrics['val_acc']:.3f}")
            else:
                if train_loss < self.best_val_loss:
                    self.best_val_loss = train_loss
                    self.best_state = copy.deepcopy(self.model.state_dict())
                    print(f"   ✓ Best model! train_loss={train_loss:.4f}")
            
            self.train_history.append(metrics)
        
        # Загружаем лучшую модель
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            print(f"   ✓ Loaded best model (loss={self.best_val_loss:.4f})")
        
        return self.model, self.train_history


# ================= ПОДГОТОВКА ДАННЫХ ДЛЯ LIGHTLYTRAIN =================
def prepare_lightly_dataset(base_dir: Path, train_sources: list, config):
    """
    Подготавливает структуру директорий для LightlyTrain.
    train: из указанных источников
    val: ВСЕГДА из data/original/val
    test: ВСЕГДА из data/original/test
    """
    
    if base_dir.exists():
        shutil.rmtree(base_dir)
    
    # Создаем структуру
    for split in ['train', 'val', 'test']:
        (base_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (base_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # ===== TRAIN: из указанных источников =====
    print(f"   Train sources: {train_sources}")
    for source in train_sources:
        src_dir = config.data_paths[source] / "train"
        _copy_split(src_dir, base_dir / "train")
    
    train_imgs = len(list((base_dir / 'train' / 'images').glob('*')))
    print(f"   Training images: {train_imgs}")
    
    # ===== VAL: ВСЕГДА из original/val =====
    print(f"   Val source: data/original/val (real data only)")
    _copy_split(config.val_path, base_dir / "val")
    val_imgs = len(list((base_dir / 'val' / 'images').glob('*')))
    print(f"   Validation images: {val_imgs}")
    
    # ===== TEST: ВСЕГДА из original/test =====
    print(f"   Test source: data/original/test (real data only)")
    _copy_split(config.test_path, base_dir / "test")
    test_imgs = len(list((base_dir / 'test' / 'images').glob('*')))
    print(f"   Test images: {test_imgs}")


def _copy_split(src_dir: Path, dst_dir: Path):
    """Копирует изображения и метки из src в dst."""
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
            # Копируем только если есть соответствующее изображение
            if list((dst_dir / "images").glob(f"{lbl_file.stem}.*")):
                shutil.copy2(lbl_file, dst_dir / "labels" / lbl_file.name)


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


# ================= ОЦЕНКА МОДЕЛИ LIGHTLYTRAIN =================
def evaluate_lightly_model(model, test_path: Path, conf_threshold: float = 0.25):
    """Оценка модели на тестовых данных (всегда реальные)."""
    
    images_dir = test_path / "images"
    labels_dir = test_path / "labels"
    
    if not images_dir.exists():
        print(f"❌ Test images not found: {images_dir}")
        return {'mAP@50': 0.0, 'mAP@75': 0.0, 'mAP@50:95': 0.0}
    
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
            print(f"⚠️  Error predicting {img_path.name}: {e}")
            continue
        
        # Обработка предсказаний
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
        
        # Загрузка ground truth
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
                        
                        # Конвертация YOLO → [x1, y1, x2, y2]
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
            except Exception as e:
                print(f"⚠️  Error reading {label_path}: {e}")
                continue
    
    print(f"   Predictions: {len(all_preds)}, Ground truth: {len(all_gts)}")
    
    if len(all_preds) == 0 or len(all_gts) == 0:
        print("⚠️  No predictions or ground truth found!")
        return {'mAP@50': 0.0, 'mAP@75': 0.0, 'mAP@50:95': 0.0}
    
    # Вычисление mAP
    iou_thresholds = [0.5, 0.75]
    all_aps = {iou_thr: [] for iou_thr in iou_thresholds}
    
    # mAP@50:95 (COCO-style)
    coco_aps = []
    for iou_thr in np.linspace(0.5, 0.95, 10):
        coco_aps.append([])
    
    for iou_threshold in iou_thresholds:
        for cls in range(config.num_classes):
            ap = _compute_ap_for_class(all_preds, all_gts, cls, iou_threshold)
            all_aps[iou_threshold].append(ap)
    
    # Per-class mAP@50 для детального анализа
    per_class_map50 = {}
    for cls in range(config.num_classes):
        ap = _compute_ap_for_class(all_preds, all_gts, cls, 0.5)
        per_class_map50[f'cls{cls}_AP50'] = ap
    
    return {
        'mAP@50': float(np.mean(all_aps[0.5])),
        'mAP@75': float(np.mean(all_aps[0.75])),
        'per_class_mAP50': per_class_map50,
        'num_predictions': len(all_preds),
        'num_ground_truth': len(all_gts)
    }


def _compute_ap_for_class(preds, gts, cls, iou_threshold):
    """Вычисляет Average Precision для одного класса."""
    cls_preds = [p for p in preds if p['class'] == cls]
    cls_gts = [g for g in gts if g['class'] == cls]
    
    if len(cls_gts) == 0:
        return 0.0
    
    if len(cls_preds) == 0:
        return 0.0
    
    # Сортировка по уверенности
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
    
    # Кумулятивные суммы
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    
    recalls = tp_cumsum / len(cls_gts)
    precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)
    
    # AP как площадь под кривой (интегрирование по recall)
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        if np.any(recalls >= t):
            ap += np.max(precisions[recalls >= t]) / 101.0
    
    return float(ap)


# ================= MAIN =================
def main():
    print("=" * 80)
    print("🔬 ДООБУЧЕНИЕ БЭКБОНА DINOv2 ДЛЯ LT-DETR")
    print("=" * 80)
    print(f"📋 Backbone: {config.backbone_name}")
    print(f"📋 Device: {config.device}")
    print(f"📋 Train strategies: {list(config.finetune_strategies.keys())}")
    print(f"📋 Validation: ALWAYS data/original/val (real data)")
    print(f"📋 Test: ALWAYS data/original/test (real data)")
    print(f"📋 Balance: {'ON' if config.balance_train_sources else 'OFF'} "
          f"(max {config.max_samples_per_source}/source)")
    
    # Проверка наличия данных
    print("\n📂 Checking data...")
    for name, path in config.data_paths.items():
        train_imgs = path / "train" / "images"
        if train_imgs.exists():
            print(f"   ✓ {name}/train: {len(list(train_imgs.glob('*')))} images")
        else:
            print(f"   ⚠️  {name}/train: NOT FOUND")
    
    val_imgs = config.val_path / "images"
    test_imgs = config.test_path / "images"
    print(f"   ✓ val (real): {len(list(val_imgs.glob('*'))) if val_imgs.exists() else 'NOT FOUND'} images")
    print(f"   ✓ test (real): {len(list(test_imgs.glob('*'))) if test_imgs.exists() else 'NOT FOUND'} images")
    
    all_results = []
    
    for strategy_name, data_sources in config.finetune_strategies.items():
        print(f"\n{'=' * 70}")
        print(f"📋 STRATEGY: {strategy_name}")
        print(f"   Train data: {data_sources if data_sources else 'none (frozen backbone)'}")
        print(f"   Val data: data/original/val (FIXED)")
        print(f"   Test data: data/original/test (FIXED)")
        print(f"{'=' * 70}")
        
        try:
            # ===== ШАГ 1: ДООБУЧЕНИЕ БЭКБОНА =====
            backbone_weights_path = None
            finetune_history = []
            
            if strategy_name != 'frozen' and data_sources:
                print("\n[1/4] Finetuning backbone (multilabel classification)...")
                
                dino = MultilabelDINOv2(
                    config.backbone_name,
                    config.num_classes,
                    unfreeze_blocks=config.unfreeze_blocks
                ).to(config.device)
                
                # Тренировочный датасет
                train_dataset = MultilabelFinetuneDataset(
                    data_sources=data_sources,
                    data_paths=config.data_paths,
                    num_classes=config.num_classes,
                    split='train',
                    max_samples_per_source=config.max_samples_per_source if config.balance_train_sources else None
                )
                
                # Валидационный датасет — ВСЕГДА реальные данные
                val_dataset = MultilabelFinetuneDataset(
                    data_sources=['original'],  # Игнорируется для split='val'
                    data_paths=config.data_paths,
                    num_classes=config.num_classes,
                    split='val'
                )
                
                print(f"\n   Train: {len(train_dataset)} images")
                print(f"   Val (real): {len(val_dataset)} images")
                
                # DataLoader'ы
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
                
                # Обучение
                trainer = MultilabelTrainer(
                    dino, config.device,
                    lr=config.finetune_lr,
                    epochs=config.finetune_epochs,
                    early_stopping_patience=config.early_stopping_patience
                )
                
                dino, finetune_history = trainer.fit(train_loader, val_loader)
                
                # Сохраняем бэкбон
                backbone_weights_path = config.results_dir / f"backbone_{strategy_name}.pth"
                dino.save_backbone(backbone_weights_path)
                
                # Очистка
                del dino, train_dataset, val_dataset, train_loader, val_loader, trainer
                torch.cuda.empty_cache()
            else:
                print("\n[1/4] Using frozen backbone (no finetuning)...")
            
            # ===== ШАГ 2: ПОДГОТОВКА ДАННЫХ ДЛЯ LT-DETR =====
            print("\n[2/4] Preparing dataset for LT-DETR...")
            
            train_sources = data_sources if data_sources else ['original']
            temp_dir = config.results_dir / f"dataset_{strategy_name}"
            prepare_lightly_dataset(temp_dir, train_sources, config)
            
            # ===== ШАГ 3: ОБУЧЕНИЕ LT-DETR =====
            print("\n[3/4] Training LT-DETR...")
            
            out_dir = config.results_dir / f"ltdetr_{strategy_name}"
            data_yaml_path = out_dir / "data.yaml"
            create_data_yaml(temp_dir, data_yaml_path, config.num_classes, config.class_names)
            
            precision = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "16-mixed"
            
            # Параметры обучения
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
            
            # Загрузка дообученного бэкбона
            if backbone_weights_path is not None and backbone_weights_path.exists():
                train_params["model_args"]["backbone_weights"] = str(backbone_weights_path.absolute())
                print(f"   🔄 Using finetuned backbone: {backbone_weights_path.name}")
            else:
                print(f"   ❄️  Using standard frozen backbone")
                train_params["model_args"]["backbone_freeze"] = True
            
            # Сохраняем конфиг
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "train_config.yaml", 'w') as f:
                yaml.dump(train_params, f, default_flow_style=False)
            
            # Запуск обучения
            start_time = datetime.now()
            lightly_train.train_object_detection(**train_params)
            training_time = (datetime.now() - start_time).total_seconds() / 3600
            
            # ===== ШАГ 4: ЗАГРУЗКА И ОЦЕНКА НА ТЕСТЕ (ВСЕГДА РЕАЛЬНЫЕ ДАННЫЕ) =====
            print("\n[4/4] Evaluating on test set (real data only)...")
            
            # Ищем лучшую модель
            best_model_path = None
            for p in [out_dir / "exported_models" / "exported_best.pt",
                       out_dir / "exported_models" / "exported_last.pt"]:
                if p.exists():
                    best_model_path = p
                    break
            
            if best_model_path is None:
                raise FileNotFoundError(f"No exported model found in {out_dir}")
            
            model = lightly_train.load_model(str(best_model_path))
            
            # Оценка на ТЕСТОВЫХ данных (реальные)
            print(f"📊 Testing on: {config.test_path}")
            metrics = evaluate_lightly_model(model, config.test_path)
            
            # ===== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ =====
            result = {
                'strategy': strategy_name,
                'train_sources': data_sources,
                'val_source': 'data/original/val (fixed)',
                'test_source': 'data/original/test (fixed)',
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
            
            print(f"\n{'─' * 50}")
            print(f"📊 Results for {strategy_name}:")
            print(f"   mAP@50: {metrics.get('mAP@50', 0):.4f}")
            print(f"   mAP@75: {metrics.get('mAP@75', 0):.4f}")
            if 'per_class_mAP50' in metrics:
                for cls_name, ap in metrics['per_class_mAP50'].items():
                    print(f"   {cls_name}: {ap:.4f}")
            print(f"{'─' * 50}")
            
            # Очистка
            del model
            torch.cuda.empty_cache()
            shutil.rmtree(temp_dir, ignore_errors=True)
            
        except Exception as e:
            print(f"\n❌ Error in {strategy_name}: {e}")
            traceback.print_exc()
            try:
                torch.cuda.empty_cache()
                shutil.rmtree(temp_dir, ignore_errors=True)
            except:
                pass
            continue
    
    # ===== ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ =====
    print("\n" + "=" * 80)
    print("📊 FINAL RESULTS")
    print("=" * 80)
    
    if all_results:
        # Таблица результатов
        print(f"\n{'Strategy':<25} {'Backbone':<12} {'mAP@50':<10} {'mAP@75':<10} {'Time(h)':<10}")
        print("-" * 70)
        
        for r in all_results:
            metrics = r.get('test_metrics', {})
            backbone = "finetuned" if r.get('backbone_weights_used') else "frozen"
            print(f"{r['strategy']:<25} {backbone:<12} "
                  f"{metrics.get('mAP@50', 0):<10.4f} {metrics.get('mAP@75', 0):<10.4f} "
                  f"{r.get('training_time_hours', 0):<10.2f}")
        
        # Сравнение с frozen baseline
        frozen = next((r for r in all_results if r['strategy'] == 'frozen'), None)
        if frozen:
            frozen_map50 = frozen.get('test_metrics', {}).get('mAP@50', 0)
            frozen_map75 = frozen.get('test_metrics', {}).get('mAP@75', 0)
            
            print(f"\n📈 Improvement over frozen baseline:")
            print(f"{'Strategy':<25} {'ΔmAP@50':<12} {'ΔmAP@75':<12}")
            print("-" * 50)
            
            for r in all_results:
                if r['strategy'] != 'frozen':
                    metrics = r.get('test_metrics', {})
                    delta50 = metrics.get('mAP@50', 0) - frozen_map50
                    delta75 = metrics.get('mAP@75', 0) - frozen_map75
                    print(f"{r['strategy']:<25} {delta50:+.4f}       {delta75:+.4f}")
        
        # Сохранение
        results_path = config.results_dir / f"final_results_{config.timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\n💾 Full results saved to: {results_path}")
        
        # Ключевой вывод
        print("\n🔑 KEY FINDINGS:")
        print(f"   Val data: ALWAYS real (data/original/val)")
        print(f"   Test data: ALWAYS real (data/original/test)")
        print(f"   This ensures fair comparison across all strategies.")
    else:
        print("❌ No results collected. Check errors above.")


if __name__ == "__main__":
    main()