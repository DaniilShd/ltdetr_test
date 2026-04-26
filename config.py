#!/usr/bin/env python3
"""
================================================================================
КОНФИГУРАЦИЯ ЭКСПЕРИМЕНТОВ ДЛЯ МАГИСТЕРСКОЙ ДИССЕРТАЦИИ
================================================================================
Тема: "Исследование эффективности синтетических данных при обучении 
       LT-DETR для задачи детекции дефектов"

ГИПОТЕЗА: Добавление синтетических данных значимо улучшает mAP@50 
         по сравнению с обучением только на реальных данных

ДИЗАЙН:
- Baseline: только реальные данные
- Варианты синтетики: 1000, 2000, 3849 изображений
- Повторы: 5 для статистической мощности >0.8

АВТОР: [Имя]
УНИВЕРСИТЕТ: [Название]
================================================================================
"""

from pathlib import Path
from datetime import datetime
import random
import numpy as np
import torch
import json


class Config:
    """Конфигурация эксперимента с документацией для диссертации."""
    
    # ============ МЕТАДАННЫЕ ЭКСПЕРИМЕНТА ============
    EXPERIMENT_TITLE = "Synthetic Data for LT-DETR Defect Detection"
    AUTHOR = "Your Name"
    SUPERVISOR = "Supervisor Name"
    UNIVERSITY = "University Name"
    
    # ============ МОДЕЛЬ ============
    model_name = "dinov3/vitt16-ltdetr-coco"
    num_classes = 4
    
    class_names = {
        0: "defect_type_1",
        1: "defect_type_2", 
        2: "defect_type_3",
        3: "defect_type_4"
    }
    
    # ============ ПУТИ К ДАННЫМ ============
    real_train_path = Path("./data/original/train")
    real_val_path = Path("./data/original/val")
    test_path = Path("./data/original/test")
    
    syn_path = Path("./data/synthetic/train")
    aug_path = Path("./data/augmented/train")
    
    # ============ ЭКСПЕРИМЕНТАЛЬНЫЙ ДИЗАЙН ============
    extra_sizes = [1000, 2000, 3849]  # ← ДОБАВЬ ЭТУ СТРОКУ
    n_repeats = 1
    max_steps = 3000
    base_seed = 42
    
    # ============ ГИПЕРПАРАМЕТРЫ ============
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 8
    img_size = 640
    freeze_backbone = True
    backbone_lr_factor = 0.1
    learning_rate = 0.0001
    
    # ============ ПАРАМЕТРЫ ОЦЕНКИ ============
    confidence_threshold = 0.25
    iou_thresholds = [0.5, 0.75]
    
    # ============ СТАТИСТИЧЕСКИЙ АНАЛИЗ ============
    alpha = 0.05
    power = 0.80
    expected_effect_size = 0.8
    correction_method = 'holm'
    
    # ============ ПУТИ СОХРАНЕНИЯ ============
    results_dir = Path("./results_ltdetr_experiment")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    @property
    def experiment_dir(self):
        """Директория конкретного эксперимента."""
        return self.results_dir / f"experiment_{self.timestamp}"
    
    def get_seeds(self):
        """Генерация seeds для воспроизводимости."""
        random.seed(self.base_seed)
        np.random.seed(self.base_seed)
        return [random.randint(0, 99999) for _ in range(self.n_repeats)]
    
    def setup_directories(self):
        """Создание структуры директорий."""
        exp_dir = self.experiment_dir
        dirs = [
            exp_dir,
            exp_dir / "figures",
            exp_dir / "models",
            exp_dir / "analysis"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        return exp_dir
    
    def save_config(self):
        """Сохранение конфигурации для документирования."""
        exp_dir = self.setup_directories()
        
        config_dict = {
            'metadata': {
                'title': self.EXPERIMENT_TITLE,
                'author': self.AUTHOR,
                'supervisor': self.SUPERVISOR,
                'university': self.UNIVERSITY,
                'hypothesis': "H₀: μ_synthetic = μ_real | H₁: μ_synthetic > μ_real",
                'timestamp': self.timestamp,
                'torch_version': torch.__version__,
                'cuda_available': torch.cuda.is_available()
            },
            'model': {
                'name': self.model_name,
                'num_classes': self.num_classes,
                'class_names': self.class_names
            },
            'experiment_design': {
                'repeats': self.n_repeats,
                'total_experiments': self.n_repeats * len(self.extra_sizes) + self.n_repeats,
                'base_seed': self.base_seed,
                'experiment_seeds': self.experiment_seeds,
                'synthetic_sizes': self.extra_sizes
            },
            'training': {
                'max_steps': self.max_steps,
                'batch_size': self.batch_size,
                'img_size': self.img_size,
                'freeze_backbone': self.freeze_backbone,
                'learning_rate': self.learning_rate,
                'device': str(self.device)
            },
            'evaluation': {
                'confidence_threshold': self.confidence_threshold,
                'iou_thresholds': self.iou_thresholds,
                'metrics_standard': 'COCO mAP (101-point interpolation)'
            },
            'statistics': {
                'alpha': self.alpha,
                'power': self.power,
                'expected_effect_size': self.expected_effect_size,
                'correction_method': self.correction_method,
                'tests': ['One-way ANOVA', "Welch's t-test", 'Holm-Bonferroni'],
                'effect_size': ["Cohen's d", "Hedges' g", 'eta-squared']
            },
            'paths': {
                'real_train': str(self.real_train_path),
                'real_val': str(self.real_val_path),
                'test': str(self.test_path),
                'synthetic': str(self.syn_path),
                'augmented': str(self.aug_path),
                'results': str(exp_dir)
            }
        }
        
        config_path = exp_dir / 'experiment_config.json'
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        
        return config_path


# ============ ИНИЦИАЛИЗАЦИЯ ============
config = Config()
random.seed(config.base_seed)
np.random.seed(config.base_seed)
config.experiment_seeds = [random.randint(0, 99999) for _ in range(config.n_repeats)]
exp_dir = config.setup_directories()
config_path = config.save_config()

print(f"✅ Конфигурация инициализирована")
print(f"📁 Директория эксперимента: {exp_dir}")
print(f"🔢 Seeds: {config.experiment_seeds}")
print(f"📊 Повторов на группу: {config.n_repeats}")
print(f"📏 Размеры синтетики: {config.extra_sizes}")
print(f"💾 Конфигурация сохранена в: {config_path}")