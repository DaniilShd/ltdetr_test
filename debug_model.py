#!/usr/bin/env python3
"""Диагностика формата вывода модели LT-DETR"""
import torch
from pathlib import Path
import lightly_train
from PIL import Image

MODEL_PATH = "results_ltdetr_experiment/experiment_20260425_184301/models/real+syn_1000_rep0_seed83810/exported_models/exported_best.pt"
TEST_DIR = Path("./data/original/test/images")

print("📦 Загрузка модели...")
model = lightly_train.load_model(MODEL_PATH)
model.eval()

print(f"📋 Тип модели: {type(model).__name__}")

# Тестовое изображение
test_images = sorted([f for f in TEST_DIR.glob("*") 
                     if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
img_path = test_images[0]
print(f"🖼️  Изображение: {img_path}")

# Получаем размер изображения
with Image.open(img_path) as img:
    img_w, img_h = img.size
    print(f"   Размер: {img_w}x{img_h}")

# ТЕСТ 1: predict без параметров
print("\n" + "="*60)
print("ТЕСТ 1: model.predict(path)")
print("="*60)
with torch.no_grad():
    results = model.predict(str(img_path))
    
print(f"Тип результата: {type(results)}")
print(f"Содержимое: {results}")

if isinstance(results, list):
    print(f"Длина списка: {len(results)}")
    for i, r in enumerate(results):
        print(f"\n  [{i}] Тип: {type(r)}")
        if isinstance(r, dict):
            print(f"      Ключи: {list(r.keys())}")
            for k, v in r.items():
                if isinstance(v, (list, torch.Tensor)):
                    print(f"      {k}: shape/length = {len(v)}")
                else:
                    print(f"      {k}: {v}")
        elif hasattr(r, '__dict__'):
            print(f"      Атрибуты: {[a for a in dir(r) if not a.startswith('_')]}")

elif isinstance(results, dict):
    print(f"Ключи словаря: {list(results.keys())}")
    for k, v in results.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
        elif isinstance(v, list):
            print(f"  {k}: list[{len(v)}]")
        else:
            print(f"  {k}: {type(v)}")

# ТЕСТ 2: Прямой forward pass
print("\n" + "="*60)
print("ТЕСТ 2: model(img_path)")
print("="*60)
with torch.no_grad():
    output = model(str(img_path))
    print(f"Тип выхода: {type(output)}")
    
    if isinstance(output, (list, tuple)):
        for i, o in enumerate(output):
            if isinstance(o, torch.Tensor):
                print(f"  [{i}] Tensor shape={o.shape}")
            elif isinstance(o, dict):
                print(f"  [{i}] Dict keys={list(o.keys())}")
            else:
                print(f"  [{i}] {type(o)}")
    elif isinstance(output, dict):
        for k, v in output.items():
            if isinstance(v, torch.Tensor):
                print(f"  {k}: shape={v.shape}")
            else:
                print(f"  {k}: {type(v)}")

# ТЕСТ 3: Ищем метод получения боксов
print("\n" + "="*60)
print("ТЕСТ 3: Поиск postprocessor'а")
print("="*60)
if hasattr(model, 'postprocessor'):
    print(f"✅ postprocessor найден: {type(model.postprocessor)}")
    print(f"   Методы: {[m for m in dir(model.postprocessor) if not m.startswith('_')]}")
else:
    print("❌ postprocessor не найден")

# Пробуем получить предикты через postprocessor
if hasattr(model, 'postprocessor'):
    with torch.no_grad():
        # Получаем сырой вывод модели
        raw_output = model(str(img_path))
        print(f"\nСырой вывод: {type(raw_output)}")
        
        # Пробуем обработать
        try:
            processed = model.postprocessor(raw_output)
            print(f"Обработанный вывод: {type(processed)}")
            if isinstance(processed, list):
                print(f"  Длина: {len(processed)}")
                if len(processed) > 0:
                    print(f"  Первый элемент: {processed[0]}")
        except Exception as e:
            print(f"Ошибка постпроцессинга: {e}")