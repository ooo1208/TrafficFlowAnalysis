#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
训练自定义YOLOv8模型
功能：
1. 使用分类好的车辆图像创建训练数据集
2. 训练自定义YOLOv8模型
3. 导出训练好的模型
"""

import os
import yaml
import shutil
import random
import cv2
import numpy as np
from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

def create_dataset(data_dir, output_dir, split_ratio=0.8):
    """
    创建YOLO格式的数据集
    
    参数:
        data_dir: 包含分类好的图像的目录
        output_dir: 输出数据集目录
        split_ratio: 训练集比例
    """
    # 创建数据集目录结构
    dataset_dir = os.path.join(output_dir, "dataset")
    images_dir = os.path.join(dataset_dir, "images")
    labels_dir = os.path.join(dataset_dir, "labels")
    
    # 创建训练和验证集目录
    train_img_dir = os.path.join(images_dir, "train")
    val_img_dir = os.path.join(images_dir, "val")
    train_label_dir = os.path.join(labels_dir, "train")
    val_label_dir = os.path.join(labels_dir, "val")
    
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)
    
    # 获取所有类别
    all_categories = [d for d in os.listdir(data_dir) 
                 if os.path.isdir(os.path.join(data_dir, d)) and d != "unclassified"]
    
    # 只使用视频中实际存在的类别
    categories = [cat for cat in all_categories if cat in ['car', 'bus', 'motorcycle', 'taxi', 'tricycle']]
    
    # 创建类别到ID的映射
    class_to_id = {cat: i for i, cat in enumerate(categories)}
    
    print(f"Found {len(all_categories)} categories in total: {all_categories}")
    print(f"Using {len(categories)} categories for training: {categories}")
    
    # 创建数据集YAML文件
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump({
            "path": os.path.abspath(dataset_dir),
            "train": "images/train",
            "val": "images/val",
            "nc": len(categories),
            "names": categories
        }, f)
    
    print(f"Created dataset YAML file: {yaml_path}")
    
    # 处理每个类别的图像
    total_images = 0
    for category in categories:
        category_dir = os.path.join(data_dir, category)
        image_files = [f for f in os.listdir(category_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # 随机打乱图像
        random.shuffle(image_files)
        
        # 划分训练集和验证集
        split_idx = int(len(image_files) * split_ratio)
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]
        
        print(f"Category {category}: {len(train_files)} train, {len(val_files)} val images")
        
        # 处理训练集图像
        for img_file in train_files:
            process_image(os.path.join(category_dir, img_file), 
                         train_img_dir, train_label_dir, 
                         class_to_id[category])
        
        # 处理验证集图像
        for img_file in val_files:
            process_image(os.path.join(category_dir, img_file), 
                         val_img_dir, val_label_dir, 
                         class_to_id[category])
        
        total_images += len(image_files)
    
    print(f"Dataset creation complete! Total images: {total_images}")
    print(f"Dataset directory: {os.path.abspath(dataset_dir)}")
    
    return yaml_path

def process_image(src_path, img_dir, label_dir, class_id):
    """
    处理单个图像，创建YOLO格式的标签
    
    参数:
        src_path: 源图像路径
        img_dir: 目标图像目录
        label_dir: 目标标签目录
        class_id: 类别ID
    """
    # 读取图像
    img = cv2.imread(src_path)
    if img is None:
        print(f"Warning: Could not read image {src_path}")
        return
    
    # 获取图像尺寸
    h, w = img.shape[:2]
    
    # 创建目标文件名
    base_name = os.path.basename(src_path)
    name_without_ext = os.path.splitext(base_name)[0]
    
    # 复制图像到目标目录
    dst_img_path = os.path.join(img_dir, base_name)
    shutil.copy(src_path, dst_img_path)
    
    # 创建YOLO格式的标签文件
    # 格式: class_id center_x center_y width height
    # 所有值都是归一化的（除以图像宽度或高度）
    label_path = os.path.join(label_dir, f"{name_without_ext}.txt")
    
    # 假设整个图像就是对象
    # 可以根据需要调整这个假设
    center_x = 0.5  # 中心点x坐标（归一化）
    center_y = 0.5  # 中心点y坐标（归一化）
    width = 1.0     # 宽度（归一化）
    height = 1.0    # 高度（归一化）
    
    with open(label_path, "w") as f:
        f.write(f"{class_id} {center_x} {center_y} {width} {height}\n")

def train_model(yaml_path, epochs=50, batch_size=16, img_size=640):
    """
    训练自定义YOLOv8模型
    
    参数:
        yaml_path: 数据集YAML文件路径
        epochs: 训练轮数
        batch_size: 批量大小
        img_size: 图像大小
    """
    print(f"Starting model training with {epochs} epochs...")
    
    # 加载预训练模型
    model = YOLO("yolov8m.pt")
    
    # 训练模型
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        patience=10,  # 早停耐心值
        save=True,    # 保存最佳模型
        device="0" if torch.cuda.is_available() else "cpu"  # 使用GPU（如果可用）
    )
    
    print("Training complete!")
    
    # 验证模型
    model.val()
    
    return model

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Train Custom YOLOv8 Model')
    parser.add_argument('--data-dir', type=str, default='extracted_vehicles',
                        help='Directory with classified vehicle images')
    parser.add_argument('--output-dir', type=str, default='custom_model',
                        help='Output directory for dataset and model')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Training batch size')
    parser.add_argument('--img-size', type=int, default=640,
                        help='Image size for training')
    parser.add_argument('--split-ratio', type=float, default=0.8,
                        help='Train/val split ratio')
    parser.add_argument('--prepare-only', action='store_true',
                        help='Only prepare dataset without training')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 创建数据集
    yaml_path = create_dataset(args.data_dir, args.output_dir, args.split_ratio)
    
    if not args.prepare_only:
        # 训练模型
        try:
            import torch
            model = train_model(yaml_path, args.epochs, args.batch_size, args.img_size)
            
            # 导出模型
            model.export(format="onnx")  # 导出为ONNX格式
            print(f"Model exported to {args.output_dir}/runs/detect/train/weights/")
        except Exception as e:
            print(f"Error during training: {e}")
            print("Make sure PyTorch is installed correctly.")
    else:
        print("Dataset preparation complete. Skipping training as requested.")

if __name__ == "__main__":
    main()
