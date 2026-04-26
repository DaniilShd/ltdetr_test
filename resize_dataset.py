# resize_dataset.py
from pathlib import Path
import cv2
from tqdm import tqdm
import argparse
import sys

def find_all_image_dirs(root_path: Path):
    """Находит все директории, содержащие изображения"""
    image_dirs = []
    
    # Ищем все папки, в которых есть изображения
    for dir_path in root_path.rglob("*"):
        if not dir_path.is_dir():
            continue
        
        # Проверяем, есть ли в директории изображения
        has_images = any(dir_path.glob("*.jpg")) or any(dir_path.glob("*.png"))
        
        if has_images:
            # Пропускаем уже обработанные (чтобы не было двойной обработки)
            # Например, если есть /data/train/images - обрабатываем только её
            # а не /data/train или /data
            parent_has_images = False
            if dir_path.parent != root_path:
                parent_has_images = any(dir_path.parent.glob("*.jpg")) or any(dir_path.parent.glob("*.png"))
            
            if not parent_has_images or dir_path.name == 'images':
                image_dirs.append(dir_path)
    
    return image_dirs

def resize_images(dataset_path: Path, target_size: int = 640):
    """Ресайзит все изображения до target_size x target_size"""
    
    if not dataset_path.exists():
        print(f"❌ Директория {dataset_path} не найдена!")
        return
    
    # Находим все директории с изображениями
    image_dirs = find_all_image_dirs(dataset_path)
    
    if not image_dirs:
        print(f"❌ Изображения не найдены в {dataset_path}")
        return
    
    print(f"Найдено {len(image_dirs)} директорий с изображениями:")
    for d in image_dirs:
        print(f"  - {d}")
    
    total_processed = 0
    
    for images_dir in image_dirs:
        # Получаем относительный путь для красивого вывода
        relative_path = images_dir.relative_to(dataset_path)
        
        # Собираем все изображения
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")) + \
                     list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.JPG")) + \
                     list(images_dir.glob("*.PNG")) + list(images_dir.glob("*.JPEG"))
        
        if not image_files:
            continue
        
        print(f"\n📁 Обработка {relative_path} ({len(image_files)} изображений)...")
        
        processed = 0
        skipped = 0
        
        for img_path in tqdm(image_files, desc=f"  Ресайз"):
            # Читаем изображение
            img = cv2.imread(str(img_path))
            if img is None:
                skipped += 1
                continue
            
            # Проверяем, нужно ли ресайзить
            h, w = img.shape[:2]
            if h == target_size and w == target_size:
                skipped += 1
                continue
            
            # Ресайз
            resized = cv2.resize(img, (target_size, target_size))
            
            # Сохраняем (перезаписываем)
            cv2.imwrite(str(img_path), resized)
            processed += 1
        
        total_processed += processed
        print(f"  ✅ Обработано: {processed}, пропущено: {skipped}")
    
    print(f"\n🎯 Всего обработано изображений: {total_processed}")

def main():
    parser = argparse.ArgumentParser(
        description="Ресайз всех изображений в датасете до заданного размера",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Обработать папку data с размером по умолчанию (640)
  python resize_dataset.py
  
  # Указать конкретную папку
  python resize_dataset.py --path /home/user/datasets/my_dataset
  
  # Указать папку и размер
  python resize_dataset.py --path ./custom_data --size 512
  
  # Короткие флаги
  python resize_dataset.py -p ./my_data -s 1024
        """
    )
    
    parser.add_argument(
        '-p', '--path',
        type=str,
        default='data',
        help='Путь к директории с данными (по умолчанию: data)'
    )
    
    parser.add_argument(
        '-s', '--size',
        type=int,
        default=640,
        help='Целевой размер изображений (по умолчанию: 640)'
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.path).resolve()
    
    print(f"Ресайз всех изображений в {dataset_path} до {args.size}x{args.size}")
    print("="*50)
    
    if not dataset_path.exists():
        print(f"❌ Директория {dataset_path} не найдена!")
        sys.exit(1)
    
    resize_images(dataset_path, target_size=args.size)
    
    print(f"\n✅ Готово! Все изображения ресайзнуты до {args.size}x{args.size}")
    print("Разметку трогать не нужно (нормализованные координаты).")

if __name__ == "__main__":
    main()