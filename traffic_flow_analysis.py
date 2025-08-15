#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Traffic Flow Analysis Tool

A real-time vehicle detection and tracking system using YOLOv8 and DeepSORT.
Supports vehicle classification, trajectory visualization, and directional counting.

Author: Your Name
Date: 2024
License: MIT
"""


import cv2
import numpy as np
import time
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO
import matplotlib.pyplot as plt
from datetime import datetime
import torch

# DeepSORT相关导入
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    # 测试是否能够创建DeepSort实例
    test_tracker = DeepSort(
        max_age=15,
        n_init=2,
        nms_max_overlap=0.7,
        max_cosine_distance=0.5,
        nn_budget=100,
        embedder="mobilenet",
        half=True,
        bgr=True,
        embedder_gpu=True
    )
    DEEPSORT_AVAILABLE = True  # 确认DeepSORT可用
    print("DeepSORT is available - using advanced tracking")
except Exception as e:
    DEEPSORT_AVAILABLE = False
    print(f"DeepSORT not available - using basic tracking. Error: {e}")

# 车辆类别ID（COCO数据集）- 只检测视频中存在的五种车辆类型
VEHICLE_CLASSES = {
    2: 'car',        # 汽车 (也用于检测出租车)
    5: 'bus',        # 公交车
    3: 'motorcycle', # 摩托车/电动车
    7: 'truck',      # 卡车 (用于检测三轮车)
}

# 英文名称映射（用于显示）
ENGLISH_NAMES = {
    'car': 'Car',
    'bus': 'Bus',
    'motorcycle': 'Motorcycle',
    'tricycle': 'Tricycle',
    'taxi': 'Taxi'
}

# 颜色映射（BGR格式）
COLOR_MAP = {
    'car': (0, 255, 0),       # 绿色
    'bus': (255, 0, 0),       # 蓝色
    'motorcycle': (255, 255, 0), # 青色
    'tricycle': (128, 0, 128), # 紫色
    'taxi': (0, 165, 255)     # 橙色
}

class TrafficFlowAnalyzer:
    def __init__(self, video_path, confidence=0.5, show_video=True, display_scale=0.7):
        """
        初始化交通流量分析器
        
        参数:
            video_path: 视频文件路径
            confidence: 检测置信度阈值
            show_video: 是否显示视频
            display_scale: 显示窗口的缩放比例（默认为0.7）
        """
        self.video_path = video_path
        self.confidence = confidence
        self.show_video = show_video
        self.display_scale = display_scale
        
        # 加载自训练模型
        print("Loading custom trained model...")
        self.model = YOLO("best.pt")
        
        # 初始化DeepSORT跟踪器
        if DEEPSORT_AVAILABLE:
            self.tracker = DeepSort(
                max_age=15,           # 减小最大跟踪丢失帧数，使ID切换更快
                n_init=2,             # 减少确认跟踪所需的连续检测次数，加快确认
                nms_max_overlap=0.7,  # 降低NMS阈值，避免过度抑制
                max_cosine_distance=0.5,  # 增大余弦距离阈值，提高匹配容忍度
                nn_budget=100,        # 限制特征库大小，提高效率
                override_track_class=None,
                embedder="mobilenet", # 特征提取器
                half=True,            # 使用半精度
                bgr=True,             # BGR格式
                embedder_gpu=True,    # 使用GPU进行特征提取
                embedder_model_name=None,
                embedder_wts=None,
                polygon=False,        # 不使用多边形检测
                today=None
            )
            print("DeepSORT tracker initialized with optimized parameters for vehicle tracking")
        else:
            self.tracker = None
            print("Using basic tracking (DeepSORT not available)")
        
        # 初始化计数器
        self.vehicle_counts = defaultdict(int)
        self.total_count = 0
        self.upward_count = 0  # 上行车辆计数
        self.downward_count = 0  # 下行车辆计数
        
        # 用于跟踪的数据结构
        self.tracked_objects = {}
        
        # 轨迹历史
        self.track_history = {}  # 存储每个ID的历史位置
        self.max_history_len = 30  # 轨迹历史最大长度
        self.counted_tracks = set()  # 已计数的跟踪ID集合
        
        # 设置检测线（用于计数）- 默认在画面中间
        self.line_position = None  # 将在视频打开后设置
        
        print("Initialization complete")
    
    def process_video(self):
        """处理视频并进行车辆检测与计数"""
        print("Starting video processing...")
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
        
        # 设置检测线位置（画面下方60%处）
        self.line_position = int(height * 0.60)  # 调整到画面下方60%处
        
        # 处理进度
        frame_count = 0
        start_time = time.time()
        
        print(f"Starting video processing, total frames: {total_frames}")
        
        # 逐帧处理视频
        print("Starting video processing...")
        while True:
            try:
                ret, frame = cap.read()
                if not ret:
                    print("End of video reached")
                    break
            except Exception as e:
                print(f"Exception when reading frame: {e}")
                break
            
            # 更新进度
            frame_count += 1
            if frame_count % 30 == 0:  # 每30帧更新一次进度
                elapsed_time = time.time() - start_time
                fps_processing = frame_count / elapsed_time
                remaining_frames = total_frames - frame_count
                eta = remaining_frames / fps_processing if fps_processing > 0 else 0
                print(f"Progress: {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%), "
                      f"Processing speed: {fps_processing:.1f} FPS, ETA: {eta:.1f} seconds")
            
                # 使用YOLO进行目标检测
            try:
                results = self.model.track(frame, persist=True, conf=0.35, classes=list(VEHICLE_CLASSES.keys()), verbose=False)
                if results is None or len(results) == 0:
                    print("No detection results!")
            except Exception as e:
                print(f"Error in YOLO detection: {e}")
                return frame  # 返回原始帧
            
            # 在原始帧上绘制检测线
            cv2.line(frame, (0, self.line_position), (width, self.line_position), (0, 255, 255), 2)
            
            # 处理检测结果
            try:
                processed_frame = self.process_detections(frame, results)
            except Exception as e:
                print(f"Error in processing detections: {e}")
                processed_frame = frame  # 发生错误时返回原始帧
            
            # 显示视频
            try:
                if self.show_video:
                    # 调整帧大小用于显示
                    display_frame = cv2.resize(processed_frame, None, fx=self.display_scale, fy=self.display_scale, interpolation=cv2.INTER_AREA)
                    cv2.imshow("Traffic Flow Analysis", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):  # 按q退出
                        print("User pressed 'q', exiting...")
                        break
            except Exception as e:
                print(f"Error displaying frame: {e}")
                break
        
        # 释放资源
        cap.release()
        cv2.destroyAllWindows()
        
        # 显示最终统计结果
        self.show_results()
        
        print(f"Video processing complete!")
    
    def process_detections(self, frame, results):
        """处理检测结果，更新计数并在帧上绘制信息"""
        if DEEPSORT_AVAILABLE and self.tracker:
            # 使用DeepSORT进行高级跟踪
            processed_frame = self.process_with_deepsort(frame, results)
        else:
            # 使用基本跟踪
            processed_frame = self.process_with_basic_tracking(frame, results)
        
        return processed_frame
    
    def process_with_deepsort(self, frame, results):
        """使用DeepSORT进行高级跟踪"""
        # 准备检测结果用于DeepSORT
        detections = []
        
        if results[0].boxes is not None:
            try:
                # 获取边界框、类别和置信度
                boxes = results[0].boxes.xyxy.cpu().numpy()  # 不转换为int，保持浮点精度
                classes = results[0].boxes.cls.cpu().numpy().astype(int)
                confidences = results[0].boxes.conf.cpu().numpy()
                
                # 准备DeepSORT所需的检测格式：([left,top,w,h], confidence, class_name)
                for box, class_id, confidence in zip(boxes, classes, confidences):
                    if class_id in VEHICLE_CLASSES:
                        x1, y1, x2, y2 = box
                        # 将xyxy格式转换为tlwh格式 (top-left x, top-left y, width, height)
                        tlwh = [x1, y1, x2 - x1, y2 - y1]
                        class_name = VEHICLE_CLASSES[class_id]
                        detections.append((tlwh, confidence, class_name))
                
                print(f"Prepared {len(detections)} detections for DeepSORT")
            except Exception as e:
                print(f"Error preparing detections: {e}")
                return frame
        
        try:
            # 使用DeepSORT更新跟踪
            tracks = self.tracker.update_tracks(detections, frame=frame)
            print(f"DeepSORT returned {len(tracks)} tracks")
            
            # 处理跟踪结果
            for track in tracks:
                if not track.is_confirmed():
                    continue
                
                track_id = track.track_id
                ltrb = track.to_ltrb()  # 获取left, top, right, bottom格式
                x1, y1, x2, y2 = map(int, ltrb)  # 转换为整数
                
                # 获取车辆类型（从track中获取）
                vehicle_type = track.get_det_class() if track.get_det_class() else 'car'
                
                # 根据车辆类型进行特殊处理
                if vehicle_type == 'truck':
                    vehicle_type = 'tricycle'  # 将truck重分类为tricycle
                
                # 如果是car类型，检查是否为出租车
                if vehicle_type == 'car':
                    # 提取车辆区域进行颜色检测
                    vehicle_region = frame[y1:y2, x1:x2]
                    if vehicle_region.size > 0:
                        # 转换为HSV颜色空间
                        hsv = cv2.cvtColor(vehicle_region, cv2.COLOR_BGR2HSV)
                        
                        # 检测黄色
                        try:
                            yellow_mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255]))
                            yellow_ratio = np.count_nonzero(yellow_mask) / max(yellow_mask.size, 1)
                        except Exception as e:
                            yellow_ratio = 0
                        
                        # 检测绿色
                        try:
                            green_mask = cv2.inRange(hsv, np.array([40, 40, 40]), np.array([80, 255, 255]))
                            green_ratio = np.count_nonzero(green_mask) / max(green_mask.size, 1)
                        except Exception as e:
                            green_ratio = 0
                        
                        # 检测出租车：黄色或绿色比例超过阈值
                        if yellow_ratio > 0.05 or green_ratio > 0.05:
                            vehicle_type = 'taxi'
                
                # 计算物体中心点
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                center_point = (center_x, center_y)
                
                # 更新轨迹历史
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                
                # 添加当前位置到轨迹历史
                self.track_history[track_id].append(center_point)
                
                # 限制轨迹历史长度
                if len(self.track_history[track_id]) > self.max_history_len:
                    self.track_history[track_id] = self.track_history[track_id][-self.max_history_len:]
                
                # 检查是否穿过检测线
                if track_id not in self.tracked_objects:
                    self.tracked_objects[track_id] = {
                        'type': vehicle_type,
                        'position': center_y,
                        'last_seen': 0,
                        'direction': None
                    }
                else:
                    prev_pos = self.tracked_objects[track_id]['position']
                    
                    # 检查是否穿过检测线（从上到下）
                    if prev_pos < self.line_position and center_y >= self.line_position:
                        if track_id not in self.counted_tracks:
                            self.vehicle_counts[vehicle_type] += 1
                            self.total_count += 1
                            self.downward_count += 1  # 下行计数增加
                            self.counted_tracks.add(track_id)
                            self.tracked_objects[track_id]['direction'] = 'down'
                    # 检查是否穿过检测线（从下到上）
                    elif prev_pos > self.line_position and center_y <= self.line_position:
                        if track_id not in self.counted_tracks:
                            self.vehicle_counts[vehicle_type] += 1
                            self.total_count += 1
                            self.upward_count += 1  # 上行计数增加
                            self.counted_tracks.add(track_id)
                            self.tracked_objects[track_id]['direction'] = 'up'
                    
                    # 更新位置
                    self.tracked_objects[track_id]['position'] = center_y
                    self.tracked_objects[track_id]['last_seen'] = 0
                
                # 计算中心点用于轨迹
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                center_point = (center_x, center_y)
                
                # 更新轨迹历史
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                
                # 添加当前位置到轨迹历史
                self.track_history[track_id].append(center_point)
                
                # 限制轨迹历史长度
                if len(self.track_history[track_id]) > self.max_history_len:
                    self.track_history[track_id] = self.track_history[track_id][-self.max_history_len:]
                
                # 绘制边界框和标签
                color = COLOR_MAP.get(vehicle_type, (0, 255, 0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # 绘制标签
                english_name = ENGLISH_NAMES.get(vehicle_type, vehicle_type)
                direction = self.tracked_objects[track_id].get('direction', '')
                direction_symbol = '↑' if direction == 'up' else '↓' if direction == 'down' else ''
                label = f"{english_name} #{track_id} {direction_symbol}"
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                # 绘制轨迹尾巴
                if len(self.track_history[track_id]) > 1:
                    # 绘制连接线
                    points = np.array(self.track_history[track_id], np.int32)
                    points = points.reshape((-1, 1, 2))
                    cv2.polylines(frame, [points], False, color, 2)
                    
                    # 绘制轨迹点，使用渐变透明度
                    for i, point in enumerate(self.track_history[track_id][:-1]):
                        # 根据点的位置计算透明度，越早的点越透明
                        alpha = 0.5 * (i + 1) / len(self.track_history[track_id])
                        point_color = (int(color[0] * alpha), int(color[1] * alpha), int(color[2] * alpha))
                        cv2.circle(frame, point, 2, point_color, -1)
        
            # 更新丢失的跟踪
            for track_id in list(self.tracked_objects.keys()):
                self.tracked_objects[track_id]['last_seen'] += 1
                if self.tracked_objects[track_id]['last_seen'] > 15:  # 15帧后删除
                    del self.tracked_objects[track_id]
        
        except Exception as e:
            print(f"Error in DeepSORT tracking: {e}")
            import traceback
            traceback.print_exc()
        
        # 在帧上显示统计信息
        self.draw_stats(frame)
        
        return frame
    
    def process_with_basic_tracking(self, frame, results):
        """使用基本跟踪（原始逻辑）"""
        # 获取检测框和跟踪ID
        if results[0].boxes is not None and hasattr(results[0].boxes, 'id') and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            # 处理每个检测到的物体
            for box, class_id, confidence, track_id in zip(boxes, classes, confidences, track_ids):
                # 检查是否为车辆类别
                if class_id in VEHICLE_CLASSES:
                    # 处理特殊情况：将某些检测重新分类
                    vehicle_type = VEHICLE_CLASSES[class_id]
                    
                    # 基于位置和大小判断是否为三轮车或出租车
                    x1, y1, x2, y2 = box
                    box_height = y2 - y1
                    box_width = x2 - x1
                    box_area = box_height * box_width
                    aspect_ratio = box_width / max(box_height, 1)
                    
                    # 检测三轮车：所有truck都视为三轮车
                    if vehicle_type == 'truck':
                        vehicle_type = 'tricycle'
                        print("Tricycle detected!")
                    
                    # 如果是汽车类别，检查是否为出租车（绿色和黄色相间）
                    if vehicle_type == 'car':
                        # 提取车辆区域进行颜色检测
                        vehicle_region = frame[y1:y2, x1:x2]
                        
                        if vehicle_region.size > 0:
                            # 转换为HSV颜色空间
                            hsv = cv2.cvtColor(vehicle_region, cv2.COLOR_BGR2HSV)
                            
                            # 检测黄色 - 添加异常处理
                            try:
                                yellow_mask = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255]))
                                yellow_ratio = np.count_nonzero(yellow_mask) / max(yellow_mask.size, 1)
                            except Exception as e:
                                print(f"Error in yellow detection: {e}")
                                yellow_ratio = 0
                            
                            # 检测绿色 - 添加异常处理
                            try:
                                green_mask = cv2.inRange(hsv, np.array([40, 40, 40]), np.array([80, 255, 255]))
                                green_ratio = np.count_nonzero(green_mask) / max(green_mask.size, 1)
                            except Exception as e:
                                print(f"Error in green detection: {e}")
                                green_ratio = 0
                            
                            # 只要检测到黄色或绿色，就直接判断为出租车
                            # 黄色或绿色比例超过阈值即可判断为出租车
                            if yellow_ratio > 0.08 or green_ratio > 0.08:
                                vehicle_type = 'taxi'
                                print(f"Taxi detected! Yellow: {yellow_ratio:.3f}, Green: {green_ratio:.3f}")
                    
                    # 计算物体中心点
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    center_point = (center_x, center_y)
                    
                    # 更新轨迹历史
                    if track_id not in self.track_history:
                        self.track_history[track_id] = []
                    
                    # 添加当前位置到轨迹历史
                    self.track_history[track_id].append(center_point)
                    
                    # 限制轨迹历史长度
                    if len(self.track_history[track_id]) > self.max_history_len:
                        self.track_history[track_id] = self.track_history[track_id][-self.max_history_len:]
                    
                    # 跟踪物体
                    if track_id not in self.tracked_objects:
                        self.tracked_objects[track_id] = {
                            'type': vehicle_type,
                            'counted': False,
                            'position': center_y,
                            'direction': None
                        }
                    else:
                        prev_pos = self.tracked_objects[track_id]['position']
                        
                        # 检查是否穿过检测线（从上到下或从下到上）
                        if prev_pos < self.line_position and center_y >= self.line_position:
                            # 从上到下穿过线（下行）
                            if not self.tracked_objects[track_id]['counted']:
                                self.vehicle_counts[vehicle_type] += 1
                                self.total_count += 1
                                self.downward_count += 1  # 下行计数增加
                                self.tracked_objects[track_id]['counted'] = True
                                self.tracked_objects[track_id]['direction'] = 'down'
                        elif prev_pos > self.line_position and center_y <= self.line_position:
                            # 从下到上穿过线（上行）
                            if not self.tracked_objects[track_id]['counted']:
                                self.vehicle_counts[vehicle_type] += 1
                                self.total_count += 1
                                self.upward_count += 1  # 上行计数增加
                                self.tracked_objects[track_id]['counted'] = True
                                self.tracked_objects[track_id]['direction'] = 'up'
                        
                        # 更新位置
                        self.tracked_objects[track_id]['position'] = center_y
                    
                    # 绘制边界框 - 调整线宽为2
                    color = COLOR_MAP.get(vehicle_type, (0, 255, 0))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # 绘制标签（类型和ID） - 减小字体大小和线宽
                    english_name = ENGLISH_NAMES.get(vehicle_type, vehicle_type)
                    direction = self.tracked_objects[track_id].get('direction', '')
                    direction_symbol = '↑' if direction == 'up' else '↓' if direction == 'down' else ''
                    label = f"{english_name} #{track_id} {direction_symbol}"
                    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                    # 绘制轨迹尾巴
                    if len(self.track_history[track_id]) > 1:
                        # 绘制连接线
                        points = np.array(self.track_history[track_id], np.int32)
                        points = points.reshape((-1, 1, 2))
                        cv2.polylines(frame, [points], False, color, 2)
                        
                        # 绘制轨迹点，使用渐变透明度
                        for i, point in enumerate(self.track_history[track_id][:-1]):
                            # 根据点的位置计算透明度，越早的点越透明
                            alpha = 0.5 * (i + 1) / len(self.track_history[track_id])
                            point_color = (int(color[0] * alpha), int(color[1] * alpha), int(color[2] * alpha))
                            cv2.circle(frame, point, 2, point_color, -1)
        
        # 在帧上显示统计信息
        self.draw_stats(frame)
        
        return frame
    
    def get_vehicle_type_from_detection(self, x1, y1, x2, y2, results):
        """从检测结果中获取车辆类型"""
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            
            # 找到最匹配的检测框
            for box, class_id in zip(boxes, classes):
                if class_id in VEHICLE_CLASSES:
                    bx1, by1, bx2, by2 = box
                    # 检查是否有重叠
                    if (x1 < bx2 and x2 > bx1 and y1 < by2 and y2 > by1):
                        return VEHICLE_CLASSES[class_id]
        
        return 'car'  # 默认返回car
    
    def draw_stats(self, frame):
        """在帧上绘制统计信息"""
        # 背景矩形 - 增加高度以容纳更多信息
        cv2.rectangle(frame, (10, 10), (200, 160), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (200, 160), (255, 255, 255), 1)
        
        # 标题 - 减小字体大小和线宽
        cv2.putText(frame, "Vehicle Count", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # 各类型车辆计数
        y_offset = 50
        for vehicle_type, count in self.vehicle_counts.items():
            english_name = ENGLISH_NAMES.get(vehicle_type, vehicle_type)
            color = COLOR_MAP.get(vehicle_type, (0, 255, 0))
            text = f"{english_name}: {count}"
            cv2.putText(frame, text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 20
        
        # 总计
        cv2.putText(frame, f"Total: {self.total_count}", (15, y_offset + 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 上行和下行计数
        cv2.putText(frame, f"Upward: {self.upward_count}", (15, y_offset + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"Downward: {self.downward_count}", (15, y_offset + 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    
    def show_results(self):
        """显示最终统计结果（柱状图）"""
        if not self.vehicle_counts:
            print("No vehicles detected")
            return
        
        print("\n===== Vehicle Count Results =====")
        for vehicle_type, count in self.vehicle_counts.items():
            english_name = ENGLISH_NAMES.get(vehicle_type, vehicle_type)
            print(f"{english_name}: {count}")
        print(f"Total: {self.total_count}")
        print(f"Upward: {self.upward_count}")
        print(f"Downward: {self.downward_count}")
        
        # 创建柱状图
        plt.figure(figsize=(12, 8))
        
        # 第一个子图：车辆类型统计
        plt.subplot(2, 1, 1)
        vehicle_types = [ENGLISH_NAMES.get(vt, vt) for vt in self.vehicle_counts.keys()]
        counts = list(self.vehicle_counts.values())
        
        bars = plt.bar(vehicle_types, counts, color=['green', 'blue', 'red', 'cyan', 'magenta'])
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom')
        
        plt.title('Vehicle Type Statistics')
        plt.xlabel('Vehicle Type')
        plt.ylabel('Count')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # 第二个子图：上行/下行统计
        plt.subplot(2, 1, 2)
        direction_labels = ['Upward', 'Downward']
        direction_counts = [self.upward_count, self.downward_count]
        direction_colors = ['#00FFFF', '#FFA500']  # 青色和橙色
        
        bars = plt.bar(direction_labels, direction_counts, color=direction_colors)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom')
        
        plt.title('Traffic Direction Statistics')
        plt.xlabel('Direction')
        plt.ylabel('Count')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        
        # 保存图表
        chart_path = f"traffic_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(chart_path)
        print(f"Statistics chart saved to: {chart_path}")
        
        # 显示图表
        plt.show()


def main():
    """主函数"""
    import argparse
    
    print("Starting Traffic Flow Analysis Tool...")
    
    parser = argparse.ArgumentParser(description='Traffic Flow Analysis Tool')
    parser.add_argument('--video', type=str, default='TrafficFlow.mp4',
                        help='Input video file path')
    parser.add_argument('--conf', type=float, default=0.4,
                        help='Detection confidence threshold')
    parser.add_argument('--no-show', action='store_true',
                        help='Do not show real-time video')
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode')
    
    args = parser.parse_args()
    
    print(f"Using video file: {args.video}")
    print(f"Confidence threshold: {args.conf}")
    print(f"Show video: {not args.no_show}")
    
    try:
        # 检查文件是否存在
        import os
        if not os.path.exists(args.video):
            print(f"Error: Video file '{args.video}' does not exist!")
            return
        
        # 创建并运行交通流量分析器
        analyzer = TrafficFlowAnalyzer(
            video_path=args.video,
            confidence=args.conf,
            show_video=not args.no_show,
            display_scale=0.5
        )
        
        # 运行处理
        analyzer.process_video()
        
    except Exception as e:
        print(f"Error in main function: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
