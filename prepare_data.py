#!/usr/bin/env python3
"""
Подготовка датасетов для экспериментов с разными комбинациями данных.
Создаёт временные директории с перемешанными реальными + синтетическими данными.
"""

import shutil
import random
from pathlib import Path
from typing import List, Optional
import yaml
from tqdm import tqdm
from config import config

random.seed(config.base_seed)


def create_mixed_dataset(
    real_path: Path,
    extra_path: Optional[Path],
    n_extra: int,
    output_path: Path,
    names: dict
) -> Path:
    """
    Создаёт датасет, копируя все реальные данные и n_extra из extra.
    
    Args:
        real_path: путь к реальным данным (images/labels)
        extra_path: путь к синтетическим/аугментированным данным
        n_extra: сколько extra-изображений добавить
        output_path: куда сохранить смешанный датасет
        names: словарь {0: "class0", 1: "class1", ...}
    
    Returns:
        Path к созданному датасету
    """
    if output_path.exists():
        shutil.rmtree(output_path)
    
    output_path.mkdir(parents=True)
    (output_path / "images").mkdir()
    (output_path / "labels").mkdir()
    
    # Копируем все реальные изображения
    real_images = sorted((real_path / "images").glob("*"))
    print(f"📂 Copying {len(real_images)} real images...")
    
    for img_path in tqdm(real_images, desc="Real images"):
        shutil.copy2(img_path, output_path / "images" / img_path.name)
        
        # Копируем соответствующий label
        label_path = real_path / "labels" / f"{img_path.stem}.txt"
        if label_path.exists():
            shutil.copy2(label_path, output_path / "labels" / f"{img_path.stem}.txt")
        else:
            # Создаём пустой label (изображение без объектов)
            (output_path / "labels" / f"{img_path.stem}.txt").touch()
    
    # Добавляем extra-изображения
    if extra_path and n_extra > 0 and (extra_path / "images").exists():
        extra_images = sorted((extra_path / "images").glob("*"))
        
        if n_extra <= len(extra_images):
            extra_images = random.sample(extra_images, n_extra)
        else:
            warning_msg = f"⚠️  Requested {n_extra} extra but only {len(extra_images)} available. Using all with oversampling."
            print(warning_msg)
            extra_images = random.choices(extra_images, k=n_extra)
        
        print(f"📂 Adding {len(extra_images)} extra images...")
        for i, img_path in enumerate(tqdm(extra_images, desc="Extra images")):
            # Копируем с переименованием для избежания конфликтов
            new_stem = f"extra_{i}_{img_path.stem}"
            shutil.copy2(img_path, output_path / "images" / f"{new_stem}{img_path.suffix}")
            
            # Копируем label
            label_path = extra_path / "labels" / f"{img_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(label_path, output_path / "labels" / f"{new_stem}.txt")
            else:
                (output_path / "labels" / f"{new_stem}.txt").touch()
    
    # Создаём data.yaml для LightlyTrain
    yaml_data = {
        "path": str(output_path.absolute()),
        "train": "images",
        "val": "images",  # временно, заменим при обучении
        "names": names
    }
    
    yaml_path = output_path / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False)
    
    print(f"✅ Created mixed dataset at {output_path}")
    print(f"   Total images: {len(list((output_path / 'images').glob('*')))}")
    return output_path


def prepare_all_datasets(names: dict) -> dict:
    """
    Готовит все необходимые датасеты для экспериментов.
    
    Returns:
        dict с путями к подготовленным датасетам
    """
    prepared = {}
    
    # 1. Baseline (только реальные)
    print("\n" + "="*50)
    print("Preparing BASELINE dataset")
    print("="*50)
    prepared['real'] = create_mixed_dataset(
        config.real_train_path,
        None,
        0,
        config.results_dir / "dataset_real",
        names
    )
    
    # 2. Real + Synthetic (разные размеры)
    if config.syn_path.exists():
        for size in config.extra_sizes:
            print(f"\n{'='*50}")
            print(f"Preparing real+syn_{size} dataset")
            print("="*50)
            prepared[f'real+syn_{size}'] = create_mixed_dataset(
                config.real_train_path,
                config.syn_path,
                size,
                config.results_dir / f"dataset_real_syn_{size}",
                names
            )
    
    # 3. Real + Augmented (разные размеры)
    if config.aug_path.exists():
        for size in config.extra_sizes:
            print(f"\n{'='*50}")
            print(f"Preparing real+aug_{size} dataset")
            print("="*50)
            prepared[f'real+aug_{size}'] = create_mixed_dataset(
                config.real_train_path,
                config.aug_path,
                size,
                config.results_dir / f"dataset_real_aug_{size}",
                names
            )
    
    # 4. Real + Syn + Aug (половина каждого)
    if config.syn_path.exists() and config.aug_path.exists():
        for size in config.extra_sizes:
            half = size // 2
            print(f"\n{'='*50}")
            print(f"Preparing real+syn+aug_{size} dataset")
            print("="*50)
            
            # Сначала создаём с синтетикой
            temp_path = config.results_dir / f"temp_mix_{size}"
            temp_dataset = create_mixed_dataset(
                config.real_train_path,
                config.syn_path,
                half,
                temp_path,
                names
            )
            
            # Затем добавляем augmented
            prepared[f'real+syn+aug_{size}'] = create_mixed_dataset(
                temp_dataset,
                config.aug_path,
                half,
                config.results_dir / f"dataset_real_syn_aug_{size}",
                names
            )
            
            # Удаляем временный датасет
            if temp_path.exists():
                shutil.rmtree(temp_path)
    
    return prepared


if __name__ == "__main__":
    # Определите свои классы
    class_names = {
        0: "defect_type_1",
        1: "defect_type_2", 
        2: "defect_type_3",
        3: "defect_type_4"
    }
    
    datasets = prepare_all_datasets(class_names)
    
    print("\n" + "="*50)
    print("✅ All datasets prepared:")
    for name, path in datasets.items():
        print(f"  {name}: {path}")