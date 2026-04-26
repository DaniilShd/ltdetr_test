#!/bin/bash
# run_all.sh - Запуск полного пайплайна экспериментов

echo "========================================="
echo "LTDETR Synthetic Data Experiment Pipeline"
echo "========================================="

# 1. Установка зависимостей
echo "Installing dependencies..."
pip install -r requirements_experiment.txt

# 2. Проверка данных
echo -e "\nChecking data structure..."
python -c "
from pathlib import Path
required = [
    './data/original/train/images',
    './data/original/train/labels',
    './data/original/val/images',
    './data/original/val/labels',
    './data/original/test/images',
    './data/original/test/labels',
]
for p in required:
    if not Path(p).exists():
        print(f'❌ Missing: {p}')
    else:
        count = len(list(Path(p).glob('*')))
        print(f'✅ {p}: {count} files')
"

# 3. Подготовка датасетов
echo -e "\nPreparing datasets..."
python prepare_data.py

# 4. Запуск основного эксперимента
echo -e "\nStarting experiment..."
python run_experiment.py

echo -e "\n✅ Pipeline completed!"