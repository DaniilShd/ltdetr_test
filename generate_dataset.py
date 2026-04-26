#!/usr/bin/env python3
"""
create_augmented_dataset_fixed.py
ИСПРАВЛЕННАЯ версия - ТОЛЬКО аугментированные данные (без оригиналов)
С возможностью задать целевой размер train
"""

import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import shutil
import random
from tqdm import tqdm
import yaml
import argparse

class AugmentedDatasetCreator:
    def __init__(self, original_path: Path, synthetic_path: Path, output_path: Path, 
                 target_train_size: int = None, use_synthetic_size: bool = True):
        """
        Args:
            original_path: путь к оригинальному датасету
            synthetic_path: путь к синтетическому датасету (для определения размера)
            output_path: путь для сохранения
            target_train_size: целевой размер train (если None, берется из synthetic)
            use_synthetic_size: использовать размер synthetic как цель
        """
        self.original_path = Path(original_path)
        self.synthetic_path = Path(synthetic_path)
        self.output_path = Path(output_path)
        
        # Определяем целевой размер train
        if target_train_size is not None:
            self.target_train_size = target_train_size
            print(f"🎯 Использую заданный целевой размер: {self.target_train_size}")
        elif use_synthetic_size:
            synthetic_train_images = list((self.synthetic_path / "train" / "images").glob("*"))
            self.target_train_size = len(synthetic_train_images)
            print(f"🎯 Целевой размер из synthetic: {self.target_train_size}")
        else:
            # Если не задано и не используем synthetic - берем оригинальный размер
            original_train = list((self.original_path / "train" / "images").glob("*"))
            self.target_train_size = len(original_train)
            print(f"🎯 Использую оригинальный размер: {self.target_train_size}")
        
        # Количество оригинальных изображений
        self.original_train_images = list((self.original_path / "train" / "images").glob("*"))
        self.num_original = len(self.original_train_images)
        
        # Генерируем все изображения с нуля
        self.num_to_generate = self.target_train_size
        
        print(f"📊 Статистика:")
        print(f"   Оригинальных в train (НЕ будут включены): {self.num_original}")
        print(f"   Целевой размер train (ТОЛЬКО аугментации): {self.target_train_size}")
        print(f"   Нужно сгенерировать: {self.num_to_generate}")
        if self.num_original > 0:
            print(f"   Изображений на оригинал: ~{self.num_to_generate / self.num_original:.2f}")
    
    def get_realistic_augmentation_pipeline(self):
        """
        РЕАЛИСТИЧНЫЕ аугментации для металлургических дефектов
        - Без зеркалирования (дефекты ориентированы)
        - Без поворотов (металл катится в одном направлении)
        - Минимальные цветовые изменения
        """
        return A.Compose([
            # Только ОЧЕНЬ легкое масштабирование (имитация расстояния до камеры)
            A.Affine(
                scale=(0.98, 1.02),          # ±2% масштаб
                translate_percent=(-0.02, 0.02),  # ±2% сдвиг
                rotate=(-2, 2),               # ±2 градуса (не больше!)
                p=0.3
            ),
            
            # Минимальные изменения яркости (разное освещение на заводе)
            A.RandomBrightnessContrast(
                brightness_limit=0.1,         # ±10% яркости
                contrast_limit=0.1,           # ±10% контраста
                p=0.4
            ),
            
            # Легкое изменение насыщенности (но не оттенка!)
            A.RandomToneCurve(
                scale=0.1,                    # Очень легкое изменение
                p=0.2
            ),
            
            # Additive noise (шум сенсора камеры)
            A.GaussNoise(
                var_limit=(5.0, 10.0),        # Очень маленький шум
                p=0.2
            ),
            
            # НЕТ HorizontalFlip!
            # НЕТ HueSaturationValue!
            # НЕТ MotionBlur!
            
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.7,               # Высокая видимость дефекта
            min_area=25                        # Минимальная площадь
        ))
    
    def get_heavy_augmentation_pipeline(self):
        """
        Более сильные аугментации (если нужно больше разнообразия)
        """
        return A.Compose([
            A.Affine(
                scale=(0.95, 1.05),
                translate_percent=(-0.05, 0.05),
                rotate=(-5, 5),
                shear=(-3, 3),
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=15,
                val_shift_limit=15,
                p=0.3
            ),
            A.GaussNoise(var_limit=(10.0, 20.0), p=0.3),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.5,
            min_area=16
        ))
    
    def read_yolo_labels(self, label_path: Path):
        """Читает YOLO разметку"""
        bboxes = []
        class_labels = []
        
        if label_path.exists() and label_path.stat().st_size > 0:
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(float(parts[0]))
                        x_center = np.clip(float(parts[1]), 0.0, 1.0)
                        y_center = np.clip(float(parts[2]), 0.0, 1.0)
                        width = np.clip(float(parts[3]), 0.0, 1.0)
                        height = np.clip(float(parts[4]), 0.0, 1.0)
                        
                        if width > 0.01 and height > 0.01:
                            bboxes.append([x_center, y_center, width, height])
                            class_labels.append(class_id)
        
        return bboxes, class_labels
    
    def write_yolo_labels(self, label_path: Path, bboxes, class_labels):
        """Записывает YOLO разметку"""
        with open(label_path, 'w') as f:
            for bbox, class_id in zip(bboxes, class_labels):
                x_center = np.clip(bbox[0], 0.0, 1.0)
                y_center = np.clip(bbox[1], 0.0, 1.0)
                width = np.clip(bbox[2], 0.0, 1.0)
                height = np.clip(bbox[3], 0.0, 1.0)
                if width > 0 and height > 0:
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    def augment_image_and_labels(self, image: np.ndarray, bboxes: list, class_labels: list, transform):
        """Применяет аугментации с проверкой"""
        if not bboxes:
            try:
                augmented = transform(image=image, bboxes=[], class_labels=[])
                return augmented['image'], [], []
            except:
                return image, [], []
        
        try:
            augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            
            # Фильтруем валидные bbox после аугментации
            valid_bboxes = []
            valid_labels = []
            for bbox, label in zip(augmented['bboxes'], augmented['class_labels']):
                x, y, w, h = bbox
                if (0 <= x <= 1 and 0 <= y <= 1 and 
                    0 < w <= 1 and 0 < h <= 1 and
                    w > 0.01 and h > 0.01):
                    valid_bboxes.append(bbox)
                    valid_labels.append(label)
            
            return augmented['image'], valid_bboxes, valid_labels
        except Exception as e:
            return image, bboxes, class_labels
    
    def create_augmented_dataset(self, augmentation_mode='light'):
        """
        Создание ТОЛЬКО аугментированного датасета (без оригиналов)
        
        Args:
            augmentation_mode: 'light' (реалистичные) или 'heavy' (сильные)
        """
        print("\n🚀 Создание ТОЛЬКО АУГМЕНТИРОВАННОГО датасета...")
        print("   ⚠️  Оригинальные изображения НЕ будут включены в train!")
        
        if augmentation_mode == 'light':
            transform = self.get_realistic_augmentation_pipeline()
            print("   Режим: ЛЕГКИЕ (реалистичные) аугментации")
        else:
            transform = self.get_heavy_augmentation_pipeline()
            print("   Режим: СИЛЬНЫЕ аугментации")
        
        # Создаём структуру папок
        for split in ['train', 'val', 'test']:
            (self.output_path / split / "images").mkdir(parents=True, exist_ok=True)
            (self.output_path / split / "labels").mkdir(parents=True, exist_ok=True)
        
        # Копируем val и test из оригинального датасета
        print("\n📁 Копирование val и test из оригинального датасета...")
        for split in ['val', 'test']:
            src_images = self.original_path / split / "images"
            src_labels = self.original_path / split / "labels"
            dst_images = self.output_path / split / "images"
            dst_labels = self.output_path / split / "labels"
            
            if src_images.exists():
                for img_path in tqdm(list(src_images.glob("*")), desc=f"  {split}/images"):
                    shutil.copy2(img_path, dst_images / img_path.name)
            
            if src_labels.exists():
                for lbl_path in tqdm(list(src_labels.glob("*.txt")), desc=f"  {split}/labels"):
                    shutil.copy2(lbl_path, dst_labels / lbl_path.name)
        
        # Генерируем ТОЛЬКО аугментации
        if self.num_to_generate > 0:
            print(f"\n🎨 Генерация ТОЛЬКО аугментированных изображений ({self.num_to_generate} шт)...")
            print(f"   (Оригиналы НЕ включаются)")
            
            dst_train_images = self.output_path / "train" / "images"
            dst_train_labels = self.output_path / "train" / "labels"
            
            image_paths = self.original_train_images.copy()
            random.shuffle(image_paths)  # Перемешиваем для разнообразия
            
            if not image_paths:
                print("❌ Нет оригинальных изображений для аугментации!")
                return
            
            generated = 0
            max_attempts = self.num_to_generate * 5  # Увеличиваем лимит попыток
            
            pbar = tqdm(total=self.num_to_generate, desc="  Генерация аугментаций")
            img_cycle_index = 0
            
            for attempt in range(max_attempts):
                if generated >= self.num_to_generate:
                    break
                
                # Циклически проходим по изображениям
                src_img_path = image_paths[img_cycle_index % len(image_paths)]
                img_cycle_index += 1
                
                src_lbl_path = self.original_path / "train" / "labels" / f"{src_img_path.stem}.txt"
                
                image = cv2.imread(str(src_img_path))
                if image is None:
                    continue
                
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                bboxes, class_labels = self.read_yolo_labels(src_lbl_path)
                
                # Пропускаем изображения без дефектов с вероятностью 70%
                if not bboxes and random.random() < 0.7:
                    continue
                
                # Применяем аугментации
                aug_image, aug_bboxes, aug_labels = self.augment_image_and_labels(
                    image, bboxes, class_labels, transform
                )
                
                # Пропускаем если были bbox но потерялись при аугментации
                if not aug_bboxes and bboxes:
                    continue
                
                aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                
                # Генерируем уникальное имя (без привязки к оригиналу)
                new_name = f"aug_{generated:06d}"
                new_img_path = dst_train_images / f"{new_name}.jpg"
                new_lbl_path = dst_train_labels / f"{new_name}.txt"
                
                # Сохраняем с проверкой на дубликат
                counter = 0
                while new_img_path.exists():
                    counter += 1
                    new_name = f"aug_{generated:06d}_{counter}"
                    new_img_path = dst_train_images / f"{new_name}.jpg"
                    new_lbl_path = dst_train_labels / f"{new_name}.txt"
                
                cv2.imwrite(str(new_img_path), aug_image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
                if aug_bboxes:
                    self.write_yolo_labels(new_lbl_path, aug_bboxes, aug_labels)
                else:
                    new_lbl_path.touch()
                
                generated += 1
                pbar.update(1)
                
                # Каждые 100 изображений меняем источник
                if img_cycle_index % 100 == 0:
                    random.shuffle(image_paths)
            
            pbar.close()
            
            if generated < self.num_to_generate:
                print(f"  ⚠️ Сгенерировано только {generated} из {self.num_to_generate}")
        
        # Создаём data.yaml
        self.create_data_yaml()
        
        print(f"\n✅ Аугментированный датасет создан (ТОЛЬКО аугментации): {self.output_path}")
        self.print_statistics()
    
    def create_data_yaml(self):
        """Создаёт data.yaml"""
        original_yaml = self.original_path / "data.yaml"
        if original_yaml.exists():
            with open(original_yaml, 'r') as f:
                config = yaml.safe_load(f)
        else:
            config = {'nc': 4, 'names': ['defect1', 'defect2', 'defect3', 'defect4']}
        
        data_config = {
            'path': str(self.output_path.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': config.get('nc', 4),
            'names': config.get('names', ['defect1', 'defect2', 'defect3', 'defect4'])
        }
        
        yaml_path = self.output_path / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False, allow_unicode=True)
    
    def print_statistics(self):
        """Выводит статистику"""
        print("\n📊 Статистика аугментированного датасета:")
        print("   ⚠️  TRAIN содержит ТОЛЬКО аугментированные изображения")
        
        for split in ['train', 'val', 'test']:
            img_dir = self.output_path / split / "images"
            lbl_dir = self.output_path / split / "labels"
            
            if img_dir.exists():
                num_images = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
                num_labels = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
                
                num_objects = 0
                if lbl_dir.exists():
                    for lbl_path in lbl_dir.glob("*.txt"):
                        if lbl_path.stat().st_size > 0:
                            with open(lbl_path, 'r') as f:
                                num_objects += len(f.readlines())
                
                print(f"  {split.upper()}: {num_images} изображений, {num_objects} объектов")


def main():
    parser = argparse.ArgumentParser(description='Создание ТОЛЬКО аугментированного датасета (без оригиналов)')
    parser.add_argument('--original_path', type=str, default='./data/original',
                        help='Путь к оригинальному датасету (для создания аугментаций)')
    parser.add_argument('--synthetic_path', type=str, default='./data/synthetic',
                        help='Путь к синтетическому датасету (для определения размера)')
    parser.add_argument('--output_path', type=str, default='./data/augmented_only',
                        help='Путь для сохранения результата')
    parser.add_argument('--target_size', type=int, default=None,
                        help='Целевой размер train (если не задан, берется из synthetic)')
    parser.add_argument('--no_synthetic_size', action='store_true',
                        help='Не использовать размер synthetic, использовать оригинальный размер')
    parser.add_argument('--augmentation_mode', type=str, default='light',
                        choices=['light', 'heavy'],
                        help='Режим аугментаций: light (реалистичные) или heavy (сильные)')
    
    args = parser.parse_args()
    
    original_path = Path(args.original_path)
    synthetic_path = Path(args.synthetic_path)
    output_path = Path(args.output_path)
    
    if not original_path.exists():
        print(f"❌ Оригинальный датасет не найден: {original_path}")
        return
    
    if not args.no_synthetic_size and not synthetic_path.exists():
        print(f"⚠️ Синтетический датасет не найден: {synthetic_path}")
        print("   Буду использовать оригинальный размер")
        use_synthetic_size = False
    else:
        use_synthetic_size = not args.no_synthetic_size
    
    creator = AugmentedDatasetCreator(
        original_path=original_path,
        synthetic_path=synthetic_path if use_synthetic_size else original_path,
        output_path=output_path,
        target_train_size=args.target_size,
        use_synthetic_size=use_synthetic_size
    )
    
    creator.create_augmented_dataset(augmentation_mode=args.augmentation_mode)


if __name__ == "__main__":
    main()