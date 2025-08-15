#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
车辆图像分类工具
功能：
1. 显示提取的车辆图像
2. 允许用户将图像分类到不同类别
3. 支持在一张图像中手动框选多个车辆并分别标注
4. 创建训练数据集文件夹结构
"""

import os
import cv2
import shutil
import argparse
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
import uuid
import json
from datetime import datetime

class VehicleClassifier:
    def __init__(self, input_dir="extracted_vehicles/unclassified", output_dir="extracted_vehicles", crop_dir="extracted_vehicles/crops"):
        """
        初始化车辆分类器
        
        参数:
            input_dir: 包含未分类车辆图像的目录
            output_dir: 分类后的输出目录
        """
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.crop_dir = crop_dir
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(crop_dir, exist_ok=True)
        
        # 默认类别（可以根据需要修改）
        self.categories = [
            "car",       # 普通小汽车
            "taxi",      # 出租车
            "bus",       # 公交车
            "truck",     # 卡车
            "tricycle",  # 三轮车
            "motorcycle",# 摩托车/电动车
            "bicycle",   # 自行车
            "other",     # 其他
            "delete"     # 删除（不使用）
        ]
        
        # 为每个类别创建目录
        for category in self.categories:
            if category != "delete":  # 不为"delete"创建目录
                os.makedirs(os.path.join(output_dir, category), exist_ok=True)
        
        # 获取所有图像文件
        self.image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.current_index = 0
        
        # 用于手动框选的变量
        self.start_x = None
        self.start_y = None
        self.current_rect = None
        self.drawing = False
        self.boxes = []  # 存储当前图像上的所有框 [(x1,y1,x2,y2,category), ...]
        self.current_image = None
        self.display_image = None
        self.scale_factor = 1.0
        self.original_size = (0, 0)
        self.current_category = None
        self.total_crops_saved = 0  # 总共保存的裁剪数量
        
        # 创建GUI
        self.setup_gui()
    
    def setup_gui(self):
        """设置图形用户界面"""
        self.root = tk.Tk()
        self.root.title("Vehicle Classifier")
        self.root.geometry("800x700")
        
        # 图像显示区域
        self.image_frame = ttk.Frame(self.root)
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.canvas = tk.Canvas(self.image_frame, cursor="cross")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 绑定鼠标事件用于框选
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        # 信息标签
        self.info_label = ttk.Label(self.root, text="")
        self.info_label.pack(pady=5)
        
        # 模式选择区域
        self.mode_frame = ttk.Frame(self.root)
        self.mode_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.mode_label = ttk.Label(self.mode_frame, text="Mode:")
        self.mode_label.pack(side=tk.LEFT, padx=5)
        
        self.mode_var = tk.StringVar(value="whole_image")
        self.whole_image_radio = ttk.Radiobutton(self.mode_frame, text="Classify Whole Image", 
                                               variable=self.mode_var, value="whole_image",
                                               command=self.update_mode)
        self.whole_image_radio.pack(side=tk.LEFT, padx=10)
        
        self.crop_radio = ttk.Radiobutton(self.mode_frame, text="Crop Multiple Vehicles", 
                                        variable=self.mode_var, value="crop",
                                        command=self.update_mode)
        self.crop_radio.pack(side=tk.LEFT, padx=10)
        
        # 按钮区域
        self.button_frame = ttk.Frame(self.root)
        self.button_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 创建分类按钮
        for i, category in enumerate(self.categories):
            btn = ttk.Button(self.button_frame, text=category.capitalize(), 
                             command=lambda cat=category: self.on_category_click(cat))
            row = i // 3
            col = i % 3
            btn.grid(row=row, column=col, padx=5, pady=5, sticky="ew")
        
        # 操作按钮区域
        self.action_frame = ttk.Frame(self.root)
        self.action_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.clear_btn = ttk.Button(self.action_frame, text="Clear All Boxes", command=self.clear_boxes)
        self.clear_btn.pack(side=tk.LEFT, padx=5)
        
        self.save_crops_btn = ttk.Button(self.action_frame, text="Save All Crops", command=self.save_all_crops)
        self.save_crops_btn.pack(side=tk.RIGHT, padx=5)
        
        # 导航按钮
        self.nav_frame = ttk.Frame(self.root)
        self.nav_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.prev_btn = ttk.Button(self.nav_frame, text="Previous", command=self.show_previous)
        self.prev_btn.pack(side=tk.LEFT, padx=5)
        
        self.next_btn = ttk.Button(self.nav_frame, text="Next", command=self.show_next)
        self.next_btn.pack(side=tk.RIGHT, padx=5)
        
        # 进度标签
        self.progress_label = ttk.Label(self.nav_frame, text="")
        self.progress_label.pack(side=tk.LEFT, padx=50)
        
        # 裁剪计数标签
        self.crop_count_label = ttk.Label(self.nav_frame, text="Crops: 0")
        self.crop_count_label.pack(side=tk.RIGHT, padx=10)
        
        # 设置按钮网格的权重
        for i in range(3):
            self.button_frame.columnconfigure(i, weight=1)
        
        # 快捷键
        self.root.bind("<Left>", lambda e: self.show_previous())
        self.root.bind("<Right>", lambda e: self.show_next())
        self.root.bind("<space>", lambda e: self.save_all_crops())  # 空格键保存裁剪
        self.root.bind("1", lambda e: self.classify_image(self.categories[0]))
        self.root.bind("2", lambda e: self.classify_image(self.categories[1]))
        self.root.bind("3", lambda e: self.classify_image(self.categories[2]))
        self.root.bind("4", lambda e: self.classify_image(self.categories[3]))
        self.root.bind("5", lambda e: self.classify_image(self.categories[4]))
        self.root.bind("6", lambda e: self.classify_image(self.categories[5]))
        self.root.bind("7", lambda e: self.classify_image(self.categories[6]))
        self.root.bind("8", lambda e: self.classify_image(self.categories[7]))
        self.root.bind("9", lambda e: self.classify_image(self.categories[8]))
        
        # 显示第一张图像
        if self.image_files:
            self.show_image()
    
    def update_mode(self):
        """更新操作模式"""
        mode = self.mode_var.get()
        if mode == "whole_image":
            self.clear_boxes()
            self.canvas.config(cursor="arrow")
        else:  # crop mode
            self.canvas.config(cursor="cross")
    
    def show_image(self):
        """显示当前图像"""
        if not self.image_files:
            self.canvas.delete("all")
            self.canvas.create_text(400, 300, text="No images found")
            self.info_label.config(text="")
            self.progress_label.config(text="")
            return
        
        # 获取当前图像文件
        image_file = self.image_files[self.current_index]
        image_path = os.path.join(self.input_dir, image_file)
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image {image_path}")
            self.image_files.pop(self.current_index)
            if self.image_files:
                self.show_image()
            return
            
        self.current_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.original_size = self.current_image.shape[:2]  # (height, width)
        
        # 调整图像大小以适应窗口
        h, w = self.current_image.shape[:2]
        max_h, max_w = 500, 700
        self.scale_factor = min(max_h / h, max_w / w)
        
        if self.scale_factor < 1:
            new_h, new_w = int(h * self.scale_factor), int(w * self.scale_factor)
            self.display_image = cv2.resize(self.current_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            self.display_image = self.current_image.copy()
        
        # 清空画布并显示图像
        self.canvas.delete("all")
        self.boxes = []  # 清空框
        
        # 转换为PhotoImage并显示
        photo = ImageTk.PhotoImage(image=Image.fromarray(self.display_image))
        self.canvas.config(width=photo.width(), height=photo.height())
        self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self.canvas.image = photo  # 保持引用
        
        # 更新信息
        self.info_label.config(text=f"File: {image_file}")
        self.progress_label.config(text=f"Image {self.current_index + 1} of {len(self.image_files)}")
        self.crop_count_label.config(text=f"Crops: {self.total_crops_saved}")
    
    def show_next(self):
        """显示下一张图像"""
        # 如果有标注框，自动保存
        if self.boxes and self.mode_var.get() == "crop":
            self.save_all_crops(auto_mode=True)
            
        if self.image_files and self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.show_image()
    
    def show_previous(self):
        """显示上一张图像"""
        # 如果有标注框，自动保存
        if self.boxes and self.mode_var.get() == "crop":
            self.save_all_crops(auto_mode=True)
            
        if self.image_files and self.current_index > 0:
            self.current_index -= 1
            self.show_image()
    
    def on_mouse_down(self, event):
        """鼠标按下事件处理"""
        if self.mode_var.get() != "crop" or self.current_image is None:
            return
            
        self.start_x = self.canvas.canvasx(event.x)
        self.start_y = self.canvas.canvasy(event.y)
        self.drawing = True
        
        # 创建新矩形
        self.current_rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.start_x, self.start_y,
            outline="red", width=2, tags="box")
    
    def on_mouse_move(self, event):
        """鼠标移动事件处理"""
        if not self.drawing or self.current_rect is None:
            return
            
        cur_x = self.canvas.canvasx(event.x)
        cur_y = self.canvas.canvasy(event.y)
        
        # 更新矩形
        self.canvas.coords(self.current_rect, self.start_x, self.start_y, cur_x, cur_y)
    
    def on_mouse_up(self, event):
        """鼠标释放事件处理"""
        if not self.drawing or self.current_rect is None:
            return
            
        self.drawing = False
        end_x = self.canvas.canvasx(event.x)
        end_y = self.canvas.canvasy(event.y)
        
        # 确保矩形有一定大小
        if abs(end_x - self.start_x) < 10 or abs(end_y - self.start_y) < 10:
            self.canvas.delete(self.current_rect)
            self.current_rect = None
            return
        
        # 确保矩形坐标是有序的 (x1 < x2, y1 < y2)
        x1 = min(self.start_x, end_x)
        y1 = min(self.start_y, end_y)
        x2 = max(self.start_x, end_x)
        y2 = max(self.start_y, end_y)
        
        # 更新矩形坐标
        self.canvas.coords(self.current_rect, x1, y1, x2, y2)
        
        # 弹出分类对话框
        self.show_category_dialog(self.current_rect, x1, y1, x2, y2)
    
    def show_category_dialog(self, rect_id, x1, y1, x2, y2):
        """显示分类对话框"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Vehicle Category")
        dialog.geometry("300x400")
        dialog.transient(self.root)  # 设置为主窗口的临时窗口
        dialog.grab_set()  # 模态对话框
        
        ttk.Label(dialog, text="Select category for this vehicle:").pack(pady=10)
        
        # 创建类别按钮
        for category in self.categories:
            if category != "delete":  # 不显示删除选项
                btn = ttk.Button(dialog, text=category.capitalize(),
                                command=lambda cat=category: self.assign_category(dialog, rect_id, x1, y1, x2, y2, cat))
                btn.pack(fill=tk.X, padx=20, pady=5)
        
        # 取消按钮
        ttk.Button(dialog, text="Cancel", 
                  command=lambda: self.cancel_box(dialog, rect_id)).pack(pady=10)
    
    def assign_category(self, dialog, rect_id, x1, y1, x2, y2, category):
        """为框分配类别"""
        dialog.destroy()
        
        # 更新矩形颜色和标签
        color = self.get_category_color(category)
        self.canvas.itemconfig(rect_id, outline=color)
        
        # 添加类别标签
        label_id = self.canvas.create_text(x1+5, y1+5, text=category.capitalize(),
                                         anchor=tk.NW, fill=color, tags="label")
        
        # 存储框信息
        self.boxes.append({
            'rect_id': rect_id,
            'label_id': label_id,
            'x1': x1,
            'y1': y1,
            'x2': x2,
            'y2': y2,
            'category': category
        })
        
        self.current_rect = None
    
    def cancel_box(self, dialog, rect_id):
        """取消框选"""
        dialog.destroy()
        self.canvas.delete(rect_id)
        self.current_rect = None
    
    def get_category_color(self, category):
        """获取类别对应的颜色"""
        colors = {
            "car": "#00FF00",      # 绿色
            "taxi": "#FFA500",    # 橙色
            "bus": "#0000FF",     # 蓝色
            "truck": "#FF0000",   # 红色
            "tricycle": "#800080", # 紫色
            "motorcycle": "#00FFFF", # 青色
            "bicycle": "#FF00FF",  # 粉色
            "other": "#FFFFFF"     # 白色
        }
        return colors.get(category, "#FFFFFF")
    
    def clear_boxes(self):
        """清除所有框"""
        for box in self.boxes:
            self.canvas.delete(box['rect_id'])
            self.canvas.delete(box['label_id'])
        self.boxes = []
    
    def save_all_crops(self, auto_mode=False):
        """保存所有裁剪的车辆图像
        
        参数:
            auto_mode: 是否为自动模式（切换图片时自动保存）
        """
        if not self.boxes or self.current_image is None:
            if not auto_mode:  # 只在手动模式下显示提示
                messagebox.showinfo("Info", "No vehicles marked for cropping.")
            return
        
        # 获取当前图像文件名（不带扩展名）
        image_file = self.image_files[self.current_index]
        base_name = os.path.splitext(image_file)[0]
        
        saved_count = 0
        for i, box in enumerate(self.boxes):
            # 计算原始图像中的坐标
            orig_x1 = int(box['x1'] / self.scale_factor)
            orig_y1 = int(box['y1'] / self.scale_factor)
            orig_x2 = int(box['x2'] / self.scale_factor)
            orig_y2 = int(box['y2'] / self.scale_factor)
            
            # 确保坐标在图像范围内
            h, w = self.original_size
            orig_x1 = max(0, min(orig_x1, w-1))
            orig_y1 = max(0, min(orig_y1, h-1))
            orig_x2 = max(0, min(orig_x2, w-1))
            orig_y2 = max(0, min(orig_y2, h-1))
            
            # 裁剪图像
            crop = self.current_image[orig_y1:orig_y2, orig_x1:orig_x2]
            if crop.size == 0:
                continue
            
            # 生成唯一文件名
            category = box['category']
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = str(uuid.uuid4())[:8]
            filename = f"{category}_{base_name}_{timestamp}_{unique_id}_{i}.jpg"
            
            # 保存到对应类别目录
            category_dir = os.path.join(self.crop_dir, category)
            os.makedirs(category_dir, exist_ok=True)
            save_path = os.path.join(category_dir, filename)
            
            # 转换回BGR并保存
            crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, crop_bgr)
            saved_count += 1
        
        if saved_count > 0:
            # 更新总裁剪数
            self.total_crops_saved += saved_count
            self.crop_count_label.config(text=f"Crops: {self.total_crops_saved}")
            
            if not auto_mode:  # 只在手动模式下显示提示
                messagebox.showinfo("Success", f"Saved {saved_count} vehicle crops to {self.crop_dir}")
            else:
                print(f"Auto-saved {saved_count} vehicle crops from current image")
        elif not auto_mode:  # 只在手动模式下显示提示
            messagebox.showinfo("Info", "No valid crops to save.")
    
    def on_category_click(self, category):
        """处理类别按钮点击事件"""
        mode = self.mode_var.get()
        
        if mode == "whole_image":
            self.classify_whole_image(category)
        else:  # crop mode
            self.current_category = category
    
    def classify_whole_image(self, category):
        """将当前整张图像分类到指定类别"""
        if not self.image_files:
            return
        
        # 如果有标注框，先自动保存
        if self.boxes and self.mode_var.get() == "crop":
            self.save_all_crops(auto_mode=True)
        
        # 获取当前图像文件
        image_file = self.image_files[self.current_index]
        src_path = os.path.join(self.input_dir, image_file)
        
        if category == "delete":
            # 删除图像
            os.remove(src_path)
            print(f"Deleted: {image_file}")
        else:
            # 移动图像到对应类别目录
            dst_dir = os.path.join(self.output_dir, category)
            dst_path = os.path.join(dst_dir, image_file)
            shutil.move(src_path, dst_path)
            print(f"Moved to {category}: {image_file}")
        
        # 从列表中移除该图像
        self.image_files.pop(self.current_index)
        
        # 调整索引
        if self.current_index >= len(self.image_files) and self.current_index > 0:
            self.current_index -= 1
        
        # 显示下一张图像
        if self.image_files:
            self.show_image()
        else:
            self.canvas.delete("all")
            self.canvas.create_text(400, 300, text="All images have been classified!")
            self.info_label.config(text="All images have been classified!")
            self.progress_label.config(text="")
    
    def run(self):
        """运行分类器"""
        if not self.image_files:
            print("No images found in the input directory.")
            return
        
        print(f"Found {len(self.image_files)} images to classify.")
        print("Starting classification GUI...")
        print("Use number keys (1-9) for quick classification.")
        
        self.root.mainloop()

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Vehicle Image Classifier')
    parser.add_argument('--input', type=str, default='extracted_vehicles/unclassified',
                        help='Input directory with unclassified images')
    parser.add_argument('--output', type=str, default='extracted_vehicles',
                        help='Output directory for classified images')
    parser.add_argument('--crop-dir', type=str, default='extracted_vehicles/crops',
                        help='Output directory for cropped vehicle images')
    
    args = parser.parse_args()
    
    # 创建并运行车辆分类器
    classifier = VehicleClassifier(
        input_dir=args.input,
        output_dir=args.output,
        crop_dir=args.crop_dir
    )
    
    classifier.run()

if __name__ == "__main__":
    main()
