#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
从视频中提取车辆图像
功能：
1. 检测视频中的车辆
2. 将每个车辆保存为单独的图像文件
3. 创建文件夹结构，便于后续分类和训练
"""

import cv2
import numpy as np
import os
import time
from pathlib import Path
from ultralytics import YOLO
import argparse
from datetime import datetime

# 车辆类别ID（COCO数据集）
VEHICLE_CLASSES = {
    2: 'car',        # 汽车
    5: 'bus',        # 公交车
    7: 'truck',      # 卡车
    3: 'motorcycle', # 摩托车/电动车
    1: 'bicycle'     # 自行车
}

class VehicleExtractor:
    def __init__(self, video_path, output_dir="extracted_vehicles", confidence=0.35, min_size=50, padding=10):
        """
        初始化车辆提取器
        
        参数:
            video_path: 视频文件路径
            output_dir: 输出目录
            confidence: 检测置信度阈值
            min_size: 最小车辆尺寸（宽度和高度的最小值）
            padding: 提取图像时在边界框周围添加的额外像素数
        """
        self.video_path = video_path
        self.output_dir = output_dir
        self.confidence = confidence
        self.min_size = min_size
        self.padding = padding
        
        # 加载YOLO模型
        print("Loading YOLOv8 model...")
        self.model = YOLO("yolov8m.pt")  # 使用YOLOv8 medium版本
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        for vehicle_type in VEHICLE_CLASSES.values():
            os.makedirs(os.path.join(output_dir, vehicle_type), exist_ok=True)
        
        # 创建未分类目录（你可以手动将这里的图像移动到对应类别文件夹）
        self.unclassified_dir = os.path.join(output_dir, "unclassified")
        os.makedirs(self.unclassified_dir, exist_ok=True)
        
        # 用于跟踪已提取的车辆
        self.extracted_vehicles = set()
        self.vehicle_count = 0
        
        print("Initialization complete")
    
    def extract_vehicles(self):
        """从视频中提取车辆图像"""
        # 打开视频文件
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video file {self.video_path}")
            return
        
        # 获取视频信息
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 处理进度
        frame_count = 0
        start_time = time.time()
        
        print(f"Starting video processing, total frames: {total_frames}")
        
        # 每隔几帧处理一次，避免提取太多相似图像
        frame_interval = 5  # 可以调整这个值
        
        # 逐帧处理视频
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 更新进度
            frame_count += 1
            
            # 每隔frame_interval帧处理一次
            if frame_count % frame_interval != 0:
                continue
            
            if frame_count % 30 == 0:  # 每30帧更新一次进度
                elapsed_time = time.time() - start_time
                fps_processing = frame_count / elapsed_time
                remaining_frames = total_frames - frame_count
                eta = remaining_frames / fps_processing if fps_processing > 0 else 0
                print(f"Progress: {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%), "
                      f"Processing speed: {fps_processing:.1f} FPS, ETA: {eta:.1f} seconds")
            
            # 使用YOLO进行目标检测
            results = self.model(frame, conf=self.confidence, classes=list(VEHICLE_CLASSES.keys()), verbose=False)
            
            # 处理检测结果
            self.process_detections(frame, results, frame_count)
        
        # 释放资源
        cap.release()
        
        print(f"Video processing complete! Extracted {self.vehicle_count} vehicle images.")
        print(f"Images saved to: {os.path.abspath(self.output_dir)}")
    
    def process_detections(self, frame, results, frame_count):
        """处理检测结果，提取车辆图像"""
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            # 处理每个检测到的物体
            for box, class_id, confidence in zip(boxes, classes, confidences):
                # 检查是否为车辆类别
                if class_id in VEHICLE_CLASSES:
                    vehicle_type = VEHICLE_CLASSES[class_id]
                    x1, y1, x2, y2 = box
                    
                    # 检查车辆大小是否满足最小尺寸要求
                    width = x2 - x1
                    height = y2 - y1
                    if min(width, height) < self.min_size:
                        continue
                    
                    # 创建唯一标识符（使用位置和大小）
                    # 这有助于避免提取同一车辆的多个非常相似的图像
                    vehicle_id = f"{x1//10}_{y1//10}_{x2//10}_{y2//10}_{class_id}"
                    
                    # 如果这个车辆（或非常相似的车辆）已经被提取，则跳过
                    if vehicle_id in self.extracted_vehicles:
                        continue
                    
                    # 添加到已提取集合
                    self.extracted_vehicles.add(vehicle_id)
                    
                    # 添加填充，但确保不超出图像边界
                    h, w = frame.shape[:2]
                    x1_pad = max(0, x1 - self.padding)
                    y1_pad = max(0, y1 - self.padding)
                    x2_pad = min(w, x2 + self.padding)
                    y2_pad = min(h, y2 + self.padding)
                    
                    # 提取车辆图像
                    vehicle_img = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                    
                    # 生成文件名
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{vehicle_type}_{frame_count}_{timestamp}_{self.vehicle_count}.jpg"
                    
                    # 保存到未分类目录
                    save_path = os.path.join(self.unclassified_dir, filename)
                    cv2.imwrite(save_path, vehicle_img)
                    
                    # 增加计数
                    self.vehicle_count += 1
                    
                    # 每提取10辆车辆打印一次信息
                    if self.vehicle_count % 10 == 0:
                        print(f"Extracted {self.vehicle_count} vehicles so far")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Vehicle Image Extractor')
    parser.add_argument('--video', type=str, default='TrafficFlow.mp4',
                        help='Input video file path')
    parser.add_argument('--output', type=str, default='extracted_vehicles',
                        help='Output directory for extracted images')
    parser.add_argument('--conf', type=float, default=0.35,
                        help='Detection confidence threshold')
    parser.add_argument('--min-size', type=int, default=50,
                        help='Minimum size of vehicle to extract')
    parser.add_argument('--padding', type=int, default=10,
                        help='Padding around vehicle bounding box')
    parser.add_argument('--interval', type=int, default=5,
                        help='Frame interval for processing')
    
    args = parser.parse_args()
    
    # 创建并运行车辆提取器
    extractor = VehicleExtractor(
        video_path=args.video,
        output_dir=args.output,
        confidence=args.conf,
        min_size=args.min_size,
        padding=args.padding
    )
    
    extractor.extract_vehicles()

if __name__ == "__main__":
    main()

