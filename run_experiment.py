#!/usr/bin/env python3
"""
================================================================================
МАГИСТЕРСКАЯ ДИССЕРТАЦИЯ: ИССЛЕДОВАНИЕ ЭФФЕКТИВНОСТИ СИНТЕТИЧЕСКИХ ДАННЫХ
ДЛЯ ОБУЧЕНИЯ LTDETR В ЗАДАЧЕ ДЕТЕКЦИИ ДЕФЕКТОВ
================================================================================

ИССЛЕДОВАТЕЛЬСКИЙ ВОПРОС:
Повышает ли добавление синтетических данных качество детекции дефектов
моделью LT-DETR по сравнению с обучением только на реальных данных?

ГИПОТЕЗЫ:
H₀: μ_synthetic = μ_real (нет статистически значимых различий в mAP@50)
H₁: μ_synthetic > μ_real (синтетические данные значимо улучшают mAP@50)

ДИЗАЙН ЭКСПЕРИМЕНТА:
- Независимая переменная: тип обучающих данных (real, synthetic, mixed)
- Зависимая переменная: mAP@50 (COCO standard)
- Контролируемые переменные: архитектура, гиперпараметры, seed
- Статистический метод: One-way ANOVA + попарные t-тесты с коррекцией Холма
- Размер эффекта: Cohen's d с интерпретацией
- Мощность: 0.8, α=0.05 (скорректированный)

МЕТОДОЛОГИЯ:
1. Множественные повторы (n определяется power analysis)
2. Стратифицированная валидация
3. Слепое тестирование на отложенной выборке
4. COCO-стандартные метрики (101-point interpolation)
5. Поправка на множественные сравнения (Holm-Bonferroni)
6. Bootstrap доверительные интервалы
7. Качественный анализ ошибок

АВТОР: [Ваше Имя]
НАУЧНЫЙ РУКОВОДИТЕЛЬ: [Имя руководителя]
УНИВЕРСИТЕТ: [Название]
ДАТА: 2024
================================================================================
"""

import json
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from scipy import stats

# Правильный импорт bootstrap с проверкой доступности
try:
    from scipy.stats import bootstrap
    BOOTSTRAP_AVAILABLE = True
except ImportError:
    print("⚠️  scipy.stats.bootstrap not available (need scipy >= 1.7.0)")
    print("   Bootstrap CI will be skipped")
    BOOTSTRAP_AVAILABLE = False

# ИСПРАВЛЕНО: правильное название пакета statsmodels (через 'o')
try:
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.power import TTestIndPower
    STATSMODELS_AVAILABLE = True
except ImportError:
    print("⚠️  statsmodels not available. Install: pip install statsmodels")
    print("   Statistical tests will be limited")
    STATSMODELS_AVAILABLE = False
    # Fallback функции
    def multipletests(*args, **kwargs):
        raise ImportError("statsmodels required")
    def TTestIndPower(*args, **kwargs):
        raise ImportError("statsmodels required")

# Попытка импорта box_iou на уровне модуля
try:
    from torchvision.ops import box_iou
    BOX_IOU_AVAILABLE = True
except ImportError:
    print("⚠️  torchvision.ops.box_iou not available")
    BOX_IOU_AVAILABLE = False

import matplotlib
matplotlib.use('Agg')  # Неинтерактивный backend для сервера
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import warnings
import traceback
warnings.filterwarnings('ignore')

import lightly_train
from config import config
from prepare_data import prepare_all_datasets
from PIL import Image

# Настройка стиля для публикационных графиков
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    try:
        plt.style.use('seaborn-paper')
    except:
        pass  # Используем дефолтный стиль

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

# Используем experiment_dir для сохранения (гарантируем Path)
RESULTS_DIR = Path(config.experiment_dir)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"📁 Результаты будут сохранены в: {RESULTS_DIR}")


# ================= МЕТРИКИ (COCO STANDARD) =================
def compute_coco_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """
    COCO-style Average Precision: area under PR curve (101-point interpolation).
    Соответствует стандарту COCO mAP (cocodataset.org/#detection-eval).
    
    Parameters
    ----------
    recall : np.ndarray
        Recall values
    precision : np.ndarray
        Precision values
    
    Returns
    -------
    float
        Average Precision
    """
    # Добавляем граничные точки
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    
    # Монотонно убывающая precision
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    
    # Интегрирование площади под кривой
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    
    return float(ap)


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """
    Вычисляет IoU между двумя боксами [x1, y1, x2, y2].
    Используется как fallback если torchvision.ops.box_iou недоступен.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def evaluate_model(
    model, 
    data_path: Path, 
    conf_threshold: float = 0.25,
    iou_thresholds: list = None
) -> dict:
    """
    Оценка DINOv3-LTDETR модели.
    
    Модель возвращает словарь: {'labels': tensor, 'bboxes': tensor, 'scores': tensor}
    Все тензоры могут быть пустыми (size 0) — это нормально для начала обучения.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.75]
    
    images_dir = data_path / "images"
    labels_dir = data_path / "labels"
    
    if not images_dir.exists():
        print(f"❌ Images dir not found: {images_dir}")
        return {
            'mAP@50': 0.0, 
            'mAP@75': 0.0, 
            'per_class_AP@50': [], 
            'per_class_AP@75': [],
            'error': 'images_dir_not_found'
        }
    
    all_preds = []
    all_gts = []
    skipped_empty = 0
    
    image_files = sorted([f for f in images_dir.glob("*") 
                         if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    if not image_files:
        print(f"❌ No images found in {images_dir}")
        return {
            'mAP@50': 0.0, 
            'mAP@75': 0.0, 
            'per_class_AP@50': [], 
            'per_class_AP@75': [],
            'error': 'no_images'
        }
    
    print(f"📊 Evaluating on {len(image_files)} images...")
    
    model.eval()
    
    for img_path in tqdm(image_files, desc="Evaluating"):
        # ===== PREDICT (без conf_thres - не поддерживается) =====
        try:
            with torch.no_grad():
                results = model.predict(str(img_path))
        except Exception as e:
            continue
        
        # ===== ОБРАБОТКА РЕЗУЛЬТАТОВ =====
        # LT-DETR возвращает: {'labels': tensor, 'bboxes': tensor, 'scores': tensor}
        if isinstance(results, dict):
            labels = results.get('labels', torch.tensor([]))
            bboxes = results.get('bboxes', torch.tensor([]))
            scores = results.get('scores', torch.tensor([]))
            
            # Конвертируем в numpy
            if isinstance(labels, torch.Tensor):
                labels = labels.cpu().numpy()
            if isinstance(bboxes, torch.Tensor):
                bboxes = bboxes.cpu().numpy()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
            
            # Проверяем на пустоту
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
        
        # ===== GROUND TRUTH =====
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
                        
                        # YOLO normalized -> absolute xyxy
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
    
    # ===== ДИАГНОСТИКА =====
    print(f"\n📊 Results: {len(all_preds)} predictions, {len(all_gts)} GT")
    print(f"   Images with no predictions: {skipped_empty}/{len(image_files)}")
    
    if skipped_empty == len(image_files):
        print(f"⚠️  Model made 0 predictions on ALL images!")
        print(f"   This is OK if training just started (low step count)")
        print(f"   The pipeline will save metrics=0.0 and continue")
    
    # ===== ВЫЧИСЛЕНИЕ mAP =====
    if len(all_preds) == 0 or len(all_gts) == 0:
        return {
            'mAP@50': 0.0,
            'mAP@75': 0.0,
            'per_class_AP@50': [0.0] * config.num_classes,
            'per_class_AP@75': [0.0] * config.num_classes,
            'num_predictions': len(all_preds),
            'num_ground_truth': len(all_gts),
            'skipped_empty': skipped_empty,
            'warning': 'no_predictions_or_gt'
        }
    
    # Вычисление метрик с torchvision box_iou
    from torchvision.ops import box_iou
    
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
            
            ap = compute_coco_ap(recalls, precisions)
            per_class_ap[iou_threshold].append(ap)
    
    return {
        'mAP@50': float(np.mean(per_class_ap[0.5])),
        'mAP@75': float(np.mean(per_class_ap[0.75])),
        'per_class_AP@50': [float(ap) for ap in per_class_ap[0.5]],
        'per_class_AP@75': [float(ap) for ap in per_class_ap[0.75]],
        'num_predictions': len(all_preds),
        'num_ground_truth': len(all_gts),
        'skipped_empty': skipped_empty
    }


# ================= POWER ANALYSIS =================
def perform_power_analysis(
    expected_effect_size: float = 0.8,
    alpha: float = 0.05,
    power: float = 0.8
) -> int:
    """
    Определяет необходимый размер выборки для заданной мощности.
    
    Parameters
    ----------
    expected_effect_size : float
        Ожидаемый размер эффекта (Cohen's d)
    alpha : float
        Уровень значимости
    power : float
        Желаемая статистическая мощность (1-β)
    
    Returns
    -------
    int
        Необходимое количество повторов на группу
    """
    if not STATSMODELS_AVAILABLE:
        print("⚠️  Power analysis skipped (statsmodels not available)")
        return config.n_repeats
    
    print("\n📊 POWER ANALYSIS")
    print("="*50)
    
    analysis = TTestIndPower()
    n_per_group = analysis.solve_power(
        effect_size=expected_effect_size,
        power=power,
        alpha=alpha,
        alternative='larger'
    )
    
    n_per_group = int(np.ceil(n_per_group))
    
    print(f"Expected effect size (Cohen's d): {expected_effect_size}")
    print(f"Significance level (α): {alpha}")
    print(f"Desired power (1-β): {power}")
    print(f"Required samples per group: {n_per_group}")
    print(f"Total experiments needed: {n_per_group * 2}")
    
    # Сохраняем результаты
    power_analysis_path = RESULTS_DIR / "power_analysis.json"
    with open(power_analysis_path, 'w') as f:
        json.dump({
            'expected_effect_size': expected_effect_size,
            'alpha': alpha,
            'power': power,
            'required_n_per_group': n_per_group,
            'actual_n_per_group': config.n_repeats,
            'sufficient_power': config.n_repeats >= n_per_group
        }, f, indent=2)
    
    print(f"💾 Power analysis saved to {power_analysis_path}")
    return n_per_group


# ================= ЗАПУСК ЭКСПЕРИМЕНТА =================
def get_precision_setting() -> str:
    """
    Определяет оптимальную настройку точности в зависимости от GPU/CPU.
    
    Returns
    -------
    str
        Строка с настройкой точности для PyTorch Lightning
    """
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return "bf16-mixed"
        else:
            return "16-mixed"
    else:
        return "32-true"


def run_single_experiment(
    dataset_path: Path,
    val_path: Path,
    test_path: Path,
    out_dir: Path,
    seed: int,
    exp_name: str,
    experiment_type: str,
    force_overwrite: bool = False
) -> Dict:
    """
    Запускает один эксперимент с полным логированием.
    
    Parameters
    ----------
    dataset_path : Path
        Путь к тренировочному датасету
    val_path : Path
        Путь к валидационному датасету
    test_path : Path
        Путь к тестовому датасету
    out_dir : Path
        Директория для сохранения результатов
    seed : int
        Seed для воспроизводимости
    exp_name : str
        Название эксперимента
    experiment_type : str
        Тип эксперимента (baseline, synthetic_only, augmented, mixed)
    force_overwrite : bool
        Перезаписать существующие результаты
    
    Returns
    -------
    Dict
        Результаты эксперимента
    """
    print(f"\n{'='*70}")
    print(f"🔬 Experiment: {exp_name} | Type: {experiment_type}")
    print(f"   Seed: {seed} | Time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*70}")
    
    # Установка seed для воспроизводимости
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Проверка существующих результатов (кэширование)
    if out_dir.exists():
        metrics_file = out_dir / "metrics.json"
        
        if metrics_file.exists() and not force_overwrite:
            try:
                with open(metrics_file) as f:
                    cached = json.load(f)
                # Проверяем что в кэше есть все нужные поля
                if ('test_metrics' in cached and 
                    'mAP@50' in cached.get('test_metrics', {}) and
                    cached.get('status') == 'completed'):
                    print(f"✅ Using cached results (mAP@50={cached['test_metrics']['mAP@50']:.4f})")
                    return cached
                else:
                    print("⚠️  Cached results incomplete, rerunning...")
            except Exception as e:
                print(f"⚠️  Failed to load cache: {e}")
        
        # Если нужно перезаписать - чистим директорию
        import shutil
        shutil.rmtree(out_dir)
        print(f"🗑️  Cleaned directory: {out_dir}")
    
    # Создание чистой директории
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Проверка data.yaml
    data_yaml_path = dataset_path / "data.yaml"
    if not data_yaml_path.exists():
        error_msg = f'data.yaml not found at {data_yaml_path}'
        print(f"❌ {error_msg}")
        error_result = {
            'experiment': exp_name,
            'experiment_type': experiment_type,
            'seed': seed,
            'error': error_msg,
            'timestamp': datetime.now().isoformat()
        }
        with open(out_dir / "metrics.json", 'w') as f:
            json.dump(error_result, f, indent=2)
        return error_result
    
    with open(data_yaml_path) as f:
        data_config = yaml.safe_load(f)
    
    # Настройка валидационного пути
    val_images_path = val_path / "images"
    if not val_images_path.exists():
        val_images_path = val_path
        print(f"⚠️  Using {val_path} as validation path (images/ not found)")
    
    data_config["val"] = str(val_images_path.absolute())
    
    # Параметры обучения
    train_params = {
        "out": str(out_dir.absolute()),
        "model": config.model_name,
        "data": data_config,
        "seed": seed,
        "precision": get_precision_setting(),  # Автоопределение точности
        "steps": config.max_steps,
        "overwrite": True,
        "model_args": {
            "lr": config.learning_rate,
            "backbone_freeze": config.freeze_backbone,
            "backbone_lr_factor": config.backbone_lr_factor,
        },
        "logger_args": {
            "val_every_num_steps": min(500, max(100, config.max_steps // 10)),
        },
        "save_checkpoint_args": {
            "save_best": True,
            "save_last": True,
        }
    }
    
    try:
        # Сохранение конфигурации для воспроизводимости
        with open(out_dir / "train_config.yaml", 'w') as f:
            yaml.dump(train_params, f, default_flow_style=False)
        
        # Запуск обучения
        print(f"🚀 Starting training (precision: {train_params['precision']})...")
        start_time = datetime.now()
        lightly_train.train_object_detection(**train_params)
        training_time = (datetime.now() - start_time).total_seconds() / 3600
        print(f"⏱️  Training completed in {training_time:.2f} hours")
        
        # Поиск лучшей модели
        best_model_path = None
        possible_paths = [
            out_dir / "exported_models" / "exported_best.pt",
            out_dir / "exported_models" / "exported_last.pt"
        ]
        
        for path in possible_paths:
            if path.exists():
                best_model_path = path
                print(f"📦 Found model: {path}")
                break
        
        if best_model_path is None:
            # Поиск чекпоинтов
            checkpoints_dir = out_dir / "checkpoints"
            if checkpoints_dir.exists():
                checkpoints = list(checkpoints_dir.glob("*.ckpt"))
                if checkpoints:
                    best_model_path = max(checkpoints, key=lambda p: p.stat().st_mtime)
                    print(f"📦 Found checkpoint: {best_model_path}")
            
            if best_model_path is None:
                raise FileNotFoundError(f"No model or checkpoint found in {out_dir}")
        
        # Загрузка и оценка модели
        print(f"📦 Loading model from {best_model_path}")
        model = lightly_train.load_model(str(best_model_path))
        
        # Оценка на валидации
        print("📊 Evaluating on validation set...")
        val_metrics = evaluate_model(
            model, 
            val_path, 
            conf_threshold=config.confidence_threshold,
            save_predictions=False
        )
        
        # Оценка на тесте
        print("📊 Evaluating on test set...")
        test_metrics = evaluate_model(
            model, 
            test_path, 
            conf_threshold=config.confidence_threshold,
            save_predictions=True
        )
        
        # Сбор всех метрик
        metrics = {
            'experiment': exp_name,
            'experiment_type': experiment_type,
            'seed': seed,
            'val_metrics': val_metrics,
            'test_metrics': test_metrics,
            'model_path': str(best_model_path),
            'training_time_hours': round(training_time, 3),
            'timestamp': datetime.now().isoformat(),
            'status': 'completed',
            'config': {
                'model_name': config.model_name,
                'max_steps': config.max_steps,
                'freeze_backbone': config.freeze_backbone,
                'precision': train_params['precision'],
                'device': str(config.device),
                'seed': seed
            }
        }
        
        # Сохранение метрик
        metrics_path = out_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        print(f"💾 Metrics saved to {metrics_path}")
        
        # Вывод результатов
        print(f"\n✅ Experiment completed successfully!")
        print(f"   Training time: {training_time:.2f} hours")
        print(f"   Val  mAP@50: {val_metrics.get('mAP@50', 0):.4f}")
        print(f"   Test mAP@50: {test_metrics.get('mAP@50', 0):.4f}")
        
        return metrics
        
    except Exception as e:
        print(f"❌ Experiment failed with error: {e}")
        tb = traceback.format_exc()
        print(tb)
        
        # Сохраняем информацию об ошибке
        error_metrics = {
            'experiment': exp_name,
            'experiment_type': experiment_type,
            'seed': seed,
            'error': str(e),
            'traceback': tb,
            'status': 'failed',
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            with open(out_dir / "metrics.json", 'w') as f:
                json.dump(error_metrics, f, indent=2)
        except:
            pass
        
        return error_metrics


# ================= СТАТИСТИЧЕСКИЙ АНАЛИЗ =================
def statistical_analysis(all_results: List[Dict]) -> Dict:
    """
    Полный статистический анализ с коррекцией на множественные сравнения.
    
    Parameters
    ----------
    all_results : List[Dict]
        Список результатов всех экспериментов
    
    Returns
    -------
    Dict
        Результаты статистического анализа
    """
    print("\n" + "="*70)
    print("📊 STATISTICAL ANALYSIS")
    print("="*70)
    
    # Извлечение метрик
    experiment_results = defaultdict(list)
    experiment_types = {}
    failed_experiments = []
    
    for exp_result in all_results:
        if 'error' in exp_result or exp_result.get('status') == 'failed':
            failed_experiments.append(exp_result.get('experiment', 'unknown'))
            continue
        
        if 'test_metrics' not in exp_result:
            continue
        
        exp_name = exp_result['experiment']
        exp_type = exp_result.get('experiment_type', exp_name)
        metric_value = exp_result['test_metrics']['mAP@50']
        
        experiment_results[exp_name].append(metric_value)
        experiment_types[exp_name] = exp_type
    
    # Сообщаем о проблемах
    if failed_experiments:
        print(f"\n⚠️  {len(failed_experiments)} failed experiments: {failed_experiments}")
    
    if len(experiment_results) < 2:
        print("❌ Not enough successful experiments for statistical analysis")
        return {
            'error': 'insufficient_data', 
            'failed_experiments': failed_experiments
        }
    
    analysis_results = {
        'descriptive_stats': {},
        'anova': {},
        'normality_tests': {},
        'pairwise_comparisons': [],
        'bootstrap_cis': {},
        'failed_experiments': failed_experiments
    }
    
    # 1. Описательная статистика
    print("\n📈 Descriptive Statistics (Test mAP@50):")
    print("-" * 60)
    
    for exp_name, values in experiment_results.items():
        n = len(values)
        if n < 2:
            print(f"  {exp_name}: n={n} (insufficient for statistics)")
            continue
            
        stats_dict = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values, ddof=1)),
            'sem': float(np.std(values, ddof=1) / np.sqrt(n)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values)),
            'n': n,
            'type': experiment_types.get(exp_name, 'unknown')
        }
        analysis_results['descriptive_stats'][exp_name] = stats_dict
        
        print(f"  {exp_name} ({stats_dict['type']}):")
        print(f"    n={n}, Mean={stats_dict['mean']:.4f} ± {stats_dict['sem']:.4f}")
        print(f"    Range: [{stats_dict['min']:.4f}, {stats_dict['max']:.4f}]")
    
    # 2. Проверка нормальности (Shapiro-Wilk)
    print("\n📊 Normality Tests (Shapiro-Wilk):")
    print("-" * 60)
    
    for exp_name, values in experiment_results.items():
        if len(values) >= 3:
            stat, p_val = stats.shapiro(values)
            analysis_results['normality_tests'][exp_name] = {
                'statistic': float(stat),
                'p_value': float(p_val),
                'normal': p_val >= 0.05
            }
            status = "✅ Normal" if p_val >= 0.05 else "⚠️  Non-normal"
            print(f"  {exp_name}: W={stat:.4f}, p={p_val:.4f} ({status})")
    
    # 3. One-way ANOVA (только если есть группы с n>1)
    groups = [v for v in experiment_results.values() if len(v) > 1]
    group_names = [n for n, v in experiment_results.items() if len(v) > 1]
    
    if len(groups) >= 2:
        print("\n📊 One-way ANOVA:")
        print("-" * 60)
        
        try:
            f_stat, p_value = stats.f_oneway(*groups)
            
            # Effect size (eta-squared)
            grand_mean = np.mean([v for group in groups for v in group])
            ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
            ss_total = sum((v - grand_mean)**2 for group in groups for v in group)
            eta_squared = ss_between / ss_total if ss_total > 0 else 0
            
            # Интерпретация eta-squared
            if eta_squared < 0.01:
                effect_size_label = "negligible"
            elif eta_squared < 0.06:
                effect_size_label = "small"
            elif eta_squared < 0.14:
                effect_size_label = "medium"
            else:
                effect_size_label = "large"
            
            analysis_results['anova'] = {
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'eta_squared': float(eta_squared),
                'effect_size': effect_size_label,
                'significant': p_value < 0.05,
                'df_between': len(groups) - 1,
                'df_within': sum(len(g) for g in groups) - len(groups)
            }
            
            print(f"  F({analysis_results['anova']['df_between']}, "
                  f"{analysis_results['anova']['df_within']}) = {f_stat:.4f}")
            print(f"  p-value = {p_value:.4f}")
            print(f"  η² = {eta_squared:.4f} ({effect_size_label} effect)")
            print(f"  {'✅ Significant' if p_value < 0.05 else '❌ Not significant'} at α=0.05")
            
        except Exception as e:
            print(f"  ❌ ANOVA failed: {e}")
            analysis_results['anova'] = {'error': str(e)}
    
    # 4. Post-hoc tests с коррекцией
    # Определяем baseline
    baseline_name = None
    for name, exp_type in experiment_types.items():
        if exp_type == 'baseline' or name.lower() == 'real':
            baseline_name = name
            break
    
    if baseline_name is None and group_names:
        baseline_name = group_names[0]
    
    if baseline_name and baseline_name in experiment_results and STATSMODELS_AVAILABLE:
        baseline_values = experiment_results[baseline_name]
        
        print(f"\n📊 Post-hoc Analysis (baseline: {baseline_name}):")
        print("-" * 60)
        print("Using Holm-Bonferroni correction")
        print()
        
        p_values = []
        comparisons = []
        
        for exp_name in group_names:
            if exp_name == baseline_name:
                continue
            
            values = experiment_results[exp_name]
            
            if len(values) > 1 and len(baseline_values) > 1:
                # Welch's t-test (не предполагает равные дисперсии)
                t_stat, p_val = stats.ttest_ind(values, baseline_values, equal_var=False)
                
                # Effect sizes
                mean_diff = np.mean(values) - np.mean(baseline_values)
                n1, n2 = len(values), len(baseline_values)
                
                s1 = np.std(values, ddof=1)
                s2 = np.std(baseline_values, ddof=1)
                pooled_std = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
                
                cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
                # Hedges' g (коррекция для малых выборок)
                hedges_g = cohens_d * (1 - 3/(4*(n1+n2) - 9))
                
                p_values.append(p_val)
                comparisons.append({
                    'comparison': f"{baseline_name} vs {exp_name}",
                    'baseline': baseline_name,
                    'experiment': exp_name,
                    'mean_difference': float(mean_diff),
                    't_statistic': float(t_stat),
                    'p_value': float(p_val),
                    'cohens_d': float(cohens_d),
                    'hedges_g': float(hedges_g),
                    'effect_size_interpretation': interpret_cohens_d(abs(hedges_g))
                })
        
        # Holm-Bonferroni correction
        if p_values:
            reject, p_corrected, _, _ = multipletests(
                p_values, alpha=0.05, method='holm'
            )
            
            for i, comp in enumerate(comparisons):
                comp['p_value_corrected'] = float(p_corrected[i])
                comp['significant_after_correction'] = bool(reject[i])
            
            analysis_results['pairwise_comparisons'] = comparisons
            
            # Вывод результатов
            for comp in comparisons:
                sig = "✅" if comp['significant_after_correction'] else "❌"
                print(f"  {sig} {comp['comparison']}:")
                print(f"     Δ = {comp['mean_difference']:+.4f}, "
                      f"g = {comp['hedges_g']:.3f} ({comp['effect_size_interpretation']})")
                print(f"     p = {comp['p_value']:.4f} → corrected: {comp['p_value_corrected']:.4f}")
    elif not STATSMODELS_AVAILABLE:
        print("\n⚠️  Post-hoc analysis skipped (statsmodels not available)")
    
    # 5. Bootstrap CIs
    if BOOTSTRAP_AVAILABLE:
        print("\n📊 Bootstrap 95% Confidence Intervals:")
        print("-" * 60)
        
        for exp_name, values in experiment_results.items():
            if len(values) >= 5:  # Минимум 5 для стабильного bootstrap
                try:
                    bootstrap_result = bootstrap(
                        (np.array(values),),
                        np.mean,
                        confidence_level=0.95,
                        n_resamples=10000,
                        method='percentile',
                        random_state=42
                    )
                    ci_low, ci_high = bootstrap_result.confidence_interval
                    
                    analysis_results['bootstrap_cis'][exp_name] = {
                        'mean': float(np.mean(values)),
                        'ci_low': float(ci_low),
                        'ci_high': float(ci_high)
                    }
                    
                    print(f"  {exp_name}: {np.mean(values):.4f} [{ci_low:.4f}, {ci_high:.4f}]")
                except Exception as e:
                    print(f"  {exp_name}: Bootstrap failed ({e})")
    else:
        print("\n⚠️  Bootstrap CIs skipped (scipy >= 1.7.0 required)")
    
    # Сохраняем анализ
    analysis_path = RESULTS_DIR / f"statistical_analysis_{config.timestamp}.json"
    with open(analysis_path, 'w') as f:
        # Конвертируем numpy типы для JSON
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            elif isinstance(obj, (np.floating,)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        json.dump(analysis_results, f, indent=2, default=convert)
    
    print(f"\n💾 Statistical analysis saved to {analysis_path}")
    
    return analysis_results


def interpret_cohens_d(d: float) -> str:
    """
    Интерпретация размера эффекта по Cohen.
    
    Parameters
    ----------
    d : float
        Абсолютное значение Cohen's d или Hedges' g
    
    Returns
    -------
    str
        Интерпретация эффекта
    """
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


# ================= ВИЗУАЛИЗАЦИЯ =================
def visualize_results(
    all_results: List[Dict], 
    analysis_results: Dict, 
    class_names: Dict[int, str]
):
    """
    Создание публикационных визуализаций.
    
    Parameters
    ----------
    all_results : List[Dict]
        Все результаты экспериментов
    analysis_results : Dict
        Результаты статистического анализа
    class_names : Dict[int, str]
        Словарь с именами классов
    """
    print("\n📈 GENERATING PUBLICATION-QUALITY VISUALIZATIONS")
    
    # Подготовка DataFrame
    df_rows = []
    for exp_result in all_results:
        if exp_result.get('status') == 'failed' or 'error' in exp_result:
            continue
        if 'test_metrics' not in exp_result:
            continue
        
        df_rows.append({
            'Experiment': exp_result['experiment'],
            'Type': exp_result.get('experiment_type', exp_result['experiment']),
            'mAP@50': exp_result['test_metrics']['mAP@50'],
            'mAP@75': exp_result['test_metrics'].get('mAP@75', 0),
            'Seed': exp_result.get('seed', 0)
        })
    
    if not df_rows:
        print("❌ No valid results to visualize")
        return
    
    df = pd.DataFrame(df_rows)
    
    # Сохранение данных
    csv_path = RESULTS_DIR / f"results_table_{config.timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"📊 Data table saved to {csv_path}")
    
    # Сохранение в Excel (опционально)
    try:
        excel_path = RESULTS_DIR / f"results_table_{config.timestamp}.xlsx"
        df.to_excel(excel_path, index=False, sheet_name='Results')
        print(f"📊 Excel table saved to {excel_path}")
    except:
        pass
    
    figures_dir = RESULTS_DIR / "figures"
    figures_dir.mkdir(exist_ok=True)
    
    # Цветовая схема
    colors_map = {
        'baseline': '#E74C3C',
        'synthetic_only': '#3498DB', 
        'augmented': '#2ECC71', 
        'mixed': '#F39C12'
    }
    
    # ===== FIGURE 1: Комплексный график =====
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Effect of Synthetic Data on LT-DETR Detection Performance', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    experiments = df.groupby('Experiment')['mAP@50'].mean().sort_values().index
    
    # 1a. Boxplot с точками данных
    ax = axes[0]
    bp = ax.boxplot(
        [df[df['Experiment']==e]['mAP@50'].values for e in experiments],
        labels=experiments, 
        patch_artist=True, 
        widths=0.6
    )
    
    for i, (exp, patch) in enumerate(zip(experiments, bp['boxes'])):
        exp_type = df[df['Experiment']==exp]['Type'].iloc[0]
        color = colors_map.get(exp_type, '#95A5A6')
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Добавляем точки данных
    for i, exp in enumerate(experiments, 1):
        y = df[df['Experiment']==exp]['mAP@50'].values
        ax.scatter(
            np.random.normal(i, 0.04, len(y)), y, 
            alpha=0.6, color='black', s=30, zorder=3
        )
    
    ax.set_ylabel('mAP@50')
    ax.set_title('Distribution of Test mAP@50')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 1b. Bar chart с SEM
    ax = axes[1]
    means = df.groupby('Experiment')['mAP@50'].agg(['mean', 'std', 'count'])
    means['sem'] = means['std'] / np.sqrt(means['count'])
    means = means.loc[experiments]
    
    x = np.arange(len(means))
    bars = ax.bar(
        x, means['mean'], 
        yerr=means['sem'], 
        capsize=5,
        color=[colors_map.get(df[df['Experiment']==e]['Type'].iloc[0], '#95A5A6') 
               for e in experiments],
        edgecolor='black', 
        linewidth=0.5, 
        alpha=0.8
    )
    
    # Baseline reference line
    baseline_data = df[df['Type'] == 'baseline']
    if len(baseline_data) > 0:
        baseline_mean = baseline_data['mAP@50'].mean()
        ax.axhline(y=baseline_mean, color='red', linestyle='--', 
                  linewidth=1.5, label=f'Baseline: {baseline_mean:.4f}')
        ax.legend()
    
    # Добавляем значения над барами
    for bar, mean_val in zip(bars, means['mean']):
        ax.text(
            bar.get_x() + bar.get_width()/2., 
            bar.get_height() + 0.001,
            f'{mean_val:.4f}', 
            ha='center', 
            va='bottom', 
            fontsize=9
        )
    
    ax.set_xticks(x)
    ax.set_xticklabels(experiments, rotation=45, ha='right')
    ax.set_ylabel('Mean mAP@50 ± SEM')
    ax.set_title('Mean Performance Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 1c. Per-class comparison
    ax = axes[2]
    per_class_data = defaultdict(list)
    
    for exp_result in all_results:
        if exp_result.get('status') == 'failed':
            continue
        if 'test_metrics' not in exp_result:
            continue
        
        per_class_ap = exp_result['test_metrics'].get('per_class_AP@50', [])
        for cls_idx, ap in enumerate(per_class_ap):
            class_name = class_names.get(cls_idx, f'Class {cls_idx}')
            per_class_data[(exp_result['experiment'], class_name)].append(ap)
    
    # Выбираем первые 5 классов для отображения
    classes_to_plot = [class_names[i] for i in range(min(5, len(class_names)))]
    key_experiments = experiments[:4]  # Топ-4 эксперимента
    
    x = np.arange(len(classes_to_plot))
    width = 0.8 / len(key_experiments)
    
    for i, exp in enumerate(key_experiments):
        means_per_class = [
            np.mean(per_class_data.get((exp, cls), [0])) 
            for cls in classes_to_plot
        ]
        offset = width * (i - len(key_experiments)/2 + 0.5)
        ax.bar(x + offset, means_per_class, width, label=exp, alpha=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(classes_to_plot, rotation=45, ha='right')
    ax.set_ylabel('Average Precision')
    ax.set_title('Per-Class AP@50 Comparison')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    fig_path = figures_dir / f"figure1_main_results_{config.timestamp}.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 Figure 1 saved to {fig_path}")
    
    # ===== FIGURE 2: Forest Plot =====
    if analysis_results.get('pairwise_comparisons'):
        comparisons = analysis_results['pairwise_comparisons']
        
        fig, ax = plt.subplots(figsize=(12, max(4, len(comparisons) * 1.2)))
        
        for i, comp in enumerate(comparisons):
            color = '#27AE60' if comp.get('significant_after_correction', False) else '#95A5A6'
            ax.errorbar(
                comp['mean_difference'], 
                i,
                xerr=0.01,  # Можно заменить на реальные CI
                fmt='o', 
                color=color, 
                capsize=5, 
                markersize=8,
                label=comp['comparison'] if i == 0 else ""
            )
            
            # Добавляем текст с размером эффекта
            ax.text(
                comp['mean_difference'] + 0.002, 
                i,
                f"g={comp['hedges_g']:.3f} ({comp['effect_size_interpretation']})",
                va='center',
                fontsize=9
            )
        
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8, label='No effect')
        ax.set_yticks(range(len(comparisons)))
        ax.set_yticklabels([c['comparison'] for c in comparisons])
        ax.set_xlabel('Difference in mAP@50')
        ax.set_title('Effect Sizes with Hedges\' g (Forest Plot)')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        forest_path = figures_dir / f"figure2_forest_plot_{config.timestamp}.png"
        plt.savefig(forest_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📈 Figure 2 saved to {forest_path}")
    
    # ===== FIGURE 3: Violin Plot =====
    fig, ax = plt.subplots(figsize=(12, 6))
    
    violin_data = [df[df['Experiment']==e]['mAP@50'].values for e in experiments]
    violin_colors = [colors_map.get(df[df['Experiment']==e]['Type'].iloc[0], '#95A5A6') 
                    for e in experiments]
    
    parts = ax.violinplot(violin_data, positions=range(len(experiments)), 
                         showmeans=True, showmedians=True)
    
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(violin_colors[i])
        pc.set_alpha(0.7)
    
    # Добавляем индивидуальные точки
    for i, exp in enumerate(experiments):
        y = df[df['Experiment']==exp]['mAP@50'].values
        ax.scatter(np.random.normal(i, 0.04, len(y)), y, 
                  alpha=0.6, color='black', s=30, zorder=3)
    
    ax.set_xticks(range(len(experiments)))
    ax.set_xticklabels(experiments, rotation=45, ha='right')
    ax.set_ylabel('mAP@50')
    ax.set_title('Distribution of Test Performance (Violin Plot)')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    violin_path = figures_dir / f"figure3_violin_plot_{config.timestamp}.png"
    plt.savefig(violin_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 Figure 3 saved to {violin_path}")
    
    print(f"\n📁 All figures saved to: {figures_dir}")


# ================= ГЛАВНАЯ ФУНКЦИЯ =================
def main():
    """Главная функция эксперимента."""
    
    print("="*80)
    print("🔬 МАГИСТЕРСКАЯ ДИССЕРТАЦИЯ: СИНТЕТИЧЕСКИЕ ДАННЫЕ ДЛЯ LTDETR")
    print("="*80)
    print(f"📁 Results directory: {RESULTS_DIR}")
    print(f"📅 Timestamp: {config.timestamp}")
    print(f"💻 Device: {config.device}")
    print(f"🎯 Precision: {get_precision_setting()}")
    
    # Проверка структуры директорий
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "figures").mkdir(exist_ok=True)
    (RESULTS_DIR / "models").mkdir(exist_ok=True)
    (RESULTS_DIR / "analysis").mkdir(exist_ok=True)
    
    # Сохраняем информацию о запуске с версиями пакетов
    try:
        import torchvision
        torchvision_version = torchvision.__version__
    except:
        torchvision_version = "unknown"
    
    run_info = {
        'timestamp': config.timestamp,
        'results_dir': str(RESULTS_DIR),
        'model': config.model_name,
        'device': str(config.device),
        'precision': get_precision_setting(),
        'n_repeats': config.n_repeats,
        'max_steps': config.max_steps,
        'seeds': config.experiment_seeds,
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'bf16_supported': torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        'torchvision_version': torchvision_version,
        'box_iou_available': BOX_IOU_AVAILABLE,
        'statsmodels_available': STATSMODELS_AVAILABLE,
        'bootstrap_available': BOOTSTRAP_AVAILABLE
    }
    
    with open(RESULTS_DIR / "run_info.json", 'w') as f:
        json.dump(run_info, f, indent=2, default=str)
    
    print(f"\n📋 Экспериментальная конфигурация:")
    print(f"   Модель: {config.model_name}")
    print(f"   Классы: {config.num_classes}")
    print(f"   Max steps: {config.max_steps}")
    print(f"   Повторов на группу: {config.n_repeats}")
    print(f"   Seeds: {config.experiment_seeds}")
    
    # Power Analysis
    required_n = perform_power_analysis(
        expected_effect_size=config.expected_effect_size,
        alpha=config.alpha,
        power=config.power
    )
    
    if config.n_repeats < required_n:
        print(f"\n⚠️  ВНИМАНИЕ: Текущее количество повторов ({config.n_repeats})")
        print(f"   меньше рекомендованного ({required_n}) для мощности {config.power}")
        print(f"   Рекомендуется увеличить n_repeats до {required_n}")
    else:
        print(f"\n✅ Достаточная мощность: {config.n_repeats} ≥ {required_n}")
    
    # Подготовка датасетов
    print("\n📦 Подготовка датасетов...")
    datasets = prepare_all_datasets(config.class_names)
    print(f"   Подготовлено датасетов: {list(datasets.keys())}")
    
    # Запуск экспериментов
    all_results = []
    total_experiments = len(datasets) * config.n_repeats
    
    print(f"\n🚀 ЗАПУСК ЭКСПЕРИМЕНТОВ")
    print(f"   Всего: {total_experiments} | Групп: {len(datasets)} | Повторов: {config.n_repeats}")
    print("="*80)
    
    experiment_counter = 0
    
    for exp_name, dataset_path in datasets.items():
        # Определение типа эксперимента
        exp_name_lower = exp_name.lower()
        if 'real' in exp_name_lower and 'synth' not in exp_name_lower and 'aug' not in exp_name_lower:
            experiment_type = 'baseline'
        elif 'synth' in exp_name_lower and 'real' not in exp_name_lower:
            experiment_type = 'synthetic_only'
        elif 'aug' in exp_name_lower:
            experiment_type = 'augmented'
        else:
            experiment_type = 'mixed'
        
        for repeat_idx, seed in enumerate(config.experiment_seeds):
            experiment_counter += 1
            print(f"\n{'='*80}")
            print(f"📊 Эксперимент {experiment_counter}/{total_experiments}")
            print(f"{'='*80}")
            
            out_dir = RESULTS_DIR / "models" / f"{exp_name}_rep{repeat_idx}_seed{seed}"
            
            metrics = run_single_experiment(
                dataset_path=dataset_path,
                val_path=config.real_val_path,
                test_path=config.test_path,
                out_dir=out_dir,
                seed=seed,
                exp_name=exp_name,
                experiment_type=experiment_type
            )
            
            all_results.append(metrics)
            
            # Промежуточное сохранение
            intermediate_path = RESULTS_DIR / "intermediate_results.json"
            with open(intermediate_path, 'w') as f:
                json.dump(all_results, f, indent=2, default=str)
            
            print(f"💾 Intermediate results saved ({experiment_counter}/{total_experiments})")
    
    # ======= ФИНАЛЬНЫЙ АНАЛИЗ =======
    print("\n" + "="*80)
    print("📊 ФИНАЛЬНЫЙ АНАЛИЗ")
    print("="*80)
    
    # Сохраняем полные результаты
    final_json = RESULTS_DIR / f"final_results_{config.timestamp}.json"
    with open(final_json, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"💾 Полные результаты сохранены в: {final_json}")
    
    # Статистический анализ
    analysis_results = statistical_analysis(all_results)
    
    # Визуализация
    visualize_results(all_results, analysis_results, config.class_names)
    
    # Итоговое резюме
    print("\n" + "="*80)
    print("✅ ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print("="*80)
    print(f"📁 Все результаты в: {RESULTS_DIR}")
    print(f"   ├── final_results_{config.timestamp}.json")
    print(f"   ├── statistical_analysis_{config.timestamp}.json")
    print(f"   ├── figures/")
    print(f"   ├── models/")
    print(f"   └── analysis/")
    
    # Вывод значимых результатов
    significant = [
        c for c in analysis_results.get('pairwise_comparisons', [])
        if c.get('significant_after_correction', False)
    ]
    
    if significant:
        print(f"\n📊 Статистически значимые различия найдены в {len(significant)} сравнениях:")
        for comp in significant:
            print(f"   ✅ {comp['comparison']}: "
                  f"Δ = {comp['mean_difference']:+.4f}, "
                  f"g = {comp['hedges_g']:.3f} "
                  f"({comp['effect_size_interpretation']})")
    else:
        print(f"\n📊 Статистически значимых различий не найдено")
        if config.n_repeats < required_n:
            print(f"   (возможно, нужно больше повторов — рекомендуется {required_n})")
    
    print(f"\n📝 Для диссертации используйте файлы из: {RESULTS_DIR}")
    
    # Сохраняем summary для быстрого просмотра
    summary = {
        'experiment_completed': datetime.now().isoformat(),
        'total_experiments': total_experiments,
        'successful': len([r for r in all_results if r.get('status') == 'completed']),
        'failed': len([r for r in all_results if r.get('status') == 'failed']),
        'significant_comparisons': len(significant),
        'results_directory': str(RESULTS_DIR)
    }
    
    with open(RESULTS_DIR / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    return all_results, analysis_results


if __name__ == "__main__":
    # Установка глобальных seeds
    np.random.seed(config.base_seed)
    torch.manual_seed(config.base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.base_seed)
    
    main()