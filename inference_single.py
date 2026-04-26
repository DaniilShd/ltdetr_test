#!/usr/bin/env python3
"""
Скрипт для быстрой проверки обученной модели на одном изображении.
Поддерживает отрисовку предсказаний и ground truth bbox из YOLO формата.
"""

import sys
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import lightly_train

# Цвета для разных классов (BGR формат для OpenCV)
COLORS = [
    (0, 255, 0),    # Зеленый - предсказания
    (255, 0, 0),    # Синий - ground truth
    (0, 0, 255),    # Красный
    (255, 255, 0),  # Голубой
    (255, 0, 255),  # Пурпурный
    (0, 255, 255),  # Желтый
]

def load_yolo_annotations(txt_path: str, image_shape: tuple):
    """
    Загружает аннотации в формате YOLO.
    Формат: class_id x_center y_center width height (нормализованные координаты)
    
    Args:
        txt_path: путь к .txt файлу с аннотациями
        image_shape: (height, width) изображения
    
    Returns:
        list of dict: [{'bbox': [x1,y1,x2,y2], 'class_id': int, 'label': str}]
    """
    annotations = []
    
    if not Path(txt_path).exists():
        print(f"Warning: Ground truth file not found: {txt_path}")
        return annotations
    
    height, width = image_shape[:2]
    
    with open(txt_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            class_id = int(parts[0])
            x_center = float(parts[1]) * width
            y_center = float(parts[2]) * height
            bbox_width = float(parts[3]) * width
            bbox_height = float(parts[4]) * height
            
            # Конвертируем в формат [x1, y1, x2, y2]
            x1 = int(x_center - bbox_width / 2)
            y1 = int(y_center - bbox_height / 2)
            x2 = int(x_center + bbox_width / 2)
            y2 = int(y_center + bbox_height / 2)
            
            annotations.append({
                'bbox': [x1, y1, x2, y2],
                'class_id': class_id,
                'score': 1.0  # ground truth имеет уверенность 1.0
            })
    
    return annotations

def draw_bboxes(image, predictions, ground_truths=None, conf_threshold=0.25):
    """
    Рисует bounding boxes на изображении.
    
    Args:
        image: PIL Image или numpy array
        predictions: словарь с ключами 'bboxes', 'labels', 'scores'
        ground_truths: список словарей с ключами 'bbox', 'class_id'
        conf_threshold: порог уверенности для отображения предсказаний
    
    Returns:
        PIL Image с нарисованными bbox
    """
    # Конвертируем в PIL Image если нужно
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    elif isinstance(image, str) or isinstance(image, Path):
        image = Image.open(image)
    
    # Создаем копию для рисования
    draw = ImageDraw.Draw(image)
    
    # Пытаемся загрузить шрифт побольше
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
        except:
            font = ImageFont.load_default()
    
    # Рисуем ground truth (синим цветом)
    if ground_truths:
        for gt in ground_truths:
            bbox = gt['bbox']
            class_id = gt['class_id']
            
            # Рисуем прямоугольник (синий, толщина 3)
            draw.rectangle(bbox, outline=(0, 0, 255), width=3)
            
            # Подпись для ground truth
            label_text = f"GT:{class_id}"
            
            # Позиция для текста (над боксом)
            text_x = bbox[0]
            text_y = bbox[1] - 25
            
            # Если текст выходит за верхнюю границу, рисуем внутри бокса
            if text_y < 0:
                text_y = bbox[1] + 5
            
            # Рисуем фон для текста
            text_bbox = draw.textbbox((text_x, text_y), label_text, font=font)
            draw.rectangle(text_bbox, fill=(0, 0, 255))
            # Рисуем текст
            draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)
    
    # Рисуем предсказания (зеленым цветом)
    if predictions and 'bboxes' in predictions:
        for bbox, label, score in zip(predictions['bboxes'], predictions['labels'], predictions['scores']):
            if score < conf_threshold:
                continue
                
            # Конвертируем в целые числа
            bbox = [int(coord) for coord in bbox]
            
            # Рисуем прямоугольник (зеленый, толщина 2)
            draw.rectangle(bbox, outline=(0, 255, 0), width=2)
            
            # Подпись с классом и уверенностью
            label_text = f"{label}: {score:.2f}"
            
            # Позиция для текста (над боксом)
            text_x = bbox[0]
            text_y = bbox[1] - 25
            
            # Если текст выходит за верхнюю границу, рисуем внутри бокса внизу
            if text_y < 0:
                text_y = bbox[3] - 25
                # Если и там не помещается, рисуем вверху бокса
                if text_y < 0:
                    text_y = bbox[1] + 5
            
            # Рисуем фон для текста
            text_bbox = draw.textbbox((text_x, text_y), label_text, font=font)
            draw.rectangle(text_bbox, fill=(0, 255, 0))
            # Рисуем текст (черным на зеленом фоне)
            draw.text((text_x, text_y), label_text, fill=(0, 0, 0), font=font)
    
    return image

def save_results(image_with_boxes, output_path: str):
    """Сохраняет изображение с нарисованными bbox."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_with_boxes.save(output_path)
    print(f"Saved result to: {output_path}")

def inspect_model(model_path: str, image_path: str, 
                  conf_threshold: float = 0.25,
                  gt_txt_path: str = None,
                  output_path: str = None):
    """
    Загружает модель, делает предсказания и отрисовывает bbox.
    
    Args:
        model_path: путь к модели .ckpt
        image_path: путь к изображению
        conf_threshold: порог уверенности
        gt_txt_path: путь к .txt файлу с ground truth (YOLO формат)
        output_path: путь для сохранения результата
    """
    print(f"Loading model from: {model_path}")
    model = lightly_train.load_model(model_path)
    
    print(f"Predicting: {image_path}")
    results = model.predict(image_path)
    
    # Фильтруем предсказания по уверенности
    if 'scores' in results:
        mask = results['scores'] >= conf_threshold
        results['bboxes'] = results['bboxes'][mask]
        results['labels'] = results['labels'][mask]
        results['scores'] = results['scores'][mask]
    
    print(f"\nFound {len(results['bboxes'])} predictions with confidence >= {conf_threshold}:")
    for i, (box, label, score) in enumerate(zip(
        results['bboxes'], results['labels'], results['scores']
    )):
        print(f"  Prediction {i+1}: class={label}, score={score:.3f}, "
              f"bbox={box.tolist() if hasattr(box, 'tolist') else box}")
    
    # Загружаем ground truth если указан
    ground_truths = None
    if gt_txt_path:
        # Загружаем изображение для получения размеров
        img = Image.open(image_path)
        img_shape = (img.height, img.width)
        ground_truths = load_yolo_annotations(gt_txt_path, img_shape)
        print(f"\nLoaded {len(ground_truths)} ground truth annotations:")
        for i, gt in enumerate(ground_truths):
            print(f"  GT {i+1}: class={gt['class_id']}, bbox={gt['bbox']}")
    
    # Рисуем bbox
    result_image = draw_bboxes(image_path, results, ground_truths, conf_threshold)
    
    # Сохраняем результат
    if output_path is None:
        # Создаем имя файла по умолчанию
        input_name = Path(image_path).stem
        output_path = f"result_{input_name}_conf{conf_threshold}.png"
    
    save_results(result_image, output_path)
    
    return results

def main():
    parser = argparse.ArgumentParser(
        description="Inference with visualization for DINOv3 LTDETR model"
    )
    parser.add_argument("model_path", type=str, 
                       help="Path to model checkpoint (.ckpt)")
    parser.add_argument("image_path", type=str,
                       help="Path to input image")
    parser.add_argument("--conf_threshold", "-c", type=float, default=0.25,
                       help="Confidence threshold for predictions (default: 0.25)")
    parser.add_argument("--gt_txt", "-g", type=str, default=None,
                       help="Path to YOLO format .txt file with ground truth annotations")
    parser.add_argument("--output", "-o", type=str, default=None,
                       help="Path to save output image (default: result_<image_name>_conf<value>.png)")
    
    args = parser.parse_args()
    
    inspect_model(
        args.model_path,
        args.image_path,
        conf_threshold=args.conf_threshold,
        gt_txt_path=args.gt_txt,
        output_path=args.output
    )

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Usage examples:")
        print("  # Только предсказания:")
        print("  python inference_single.py model.ckpt image.jpg")
        print("\n  # С предсказаниями и ground truth:")
        print("  python inference_single.py model.ckpt image.jpg --gt_txt annotations.txt")
        print("\n  # С настройкой порога уверенности:")
        print("  python inference_single.py model.ckpt image.jpg -c 0.5 -o output.png")
        print("\n  # Полный пример:")
        print("  python inference_single.py best.ckpt test.jpg --gt_txt test.txt --conf_threshold 0.3 --output result.png")
        sys.exit(1)
    
    main()