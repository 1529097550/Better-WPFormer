import sys
import os
import cv2
import numpy as np
from PIL import Image, ImageQt
import torch
import torchvision.transforms as transforms
from model.WPFormer import WPFormer
import torch.nn.functional as F

from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QLabel, QPushButton, QSlider, QFileDialog,
                             QGroupBox, QComboBox, QSpinBox, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage

class DetectionThread(QThread):
    """检测线程，避免UI卡顿"""
    finished = pyqtSignal(dict)
    
    def __init__(self, model, image_path, threshold=0.1):
        super().__init__()
        self.model = model
        self.image_path = image_path
        self.threshold = threshold
        
    def run(self):
        try:
            # 预处理图像
            transform = transforms.Compose([
                transforms.Resize((384, 384)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            
            original_image = Image.open(self.image_path).convert("RGB")
            input_tensor = transform(original_image).unsqueeze(0)
            
            # 推理
            with torch.no_grad():
                input_tensor = input_tensor.to(self.device)
                predictions_mask = self.model(input_tensor)
                reconstructed = predictions_mask[-1]
                anomaly_score = F.mse_loss(reconstructed, input_tensor, reduction='none').mean(dim=1, keepdim=True)
                anomaly_score = anomaly_score.data.cpu().numpy().squeeze()
            
            # 后处理
            results = self.postprocess_results(anomaly_score, original_image.size, self.threshold)
            results['original_image'] = np.array(original_image)
            self.finished.emit(results)
            
        except Exception as e:
            self.finished.emit({'error': str(e)})
    
    def postprocess_results(self, anomaly_score_raw, original_size, threshold):
        """后处理结果"""
        # 确保anomaly_score_raw是numpy数组
        if isinstance(anomaly_score_raw, np.ndarray):
            anomaly_score = anomaly_score_raw
        else:
            anomaly_score = np.array(anomaly_score_raw)
        
        # 归一化到0-1
        anomaly_score = (anomaly_score - anomaly_score.min()) / (anomaly_score.max() - anomaly_score.min() + 1e-8)
        
        # 转换为0-255的热力图
        heatmap = (anomaly_score * 255).astype(np.uint8)
        
        # 调整到原始图像尺寸
        if isinstance(original_size, tuple) and len(original_size) == 2:
            heatmap_resized = cv2.resize(heatmap, original_size, interpolation=cv2.INTER_LINEAR)
        else:
            # 如果original_size不是期望的格式，使用默认尺寸
            heatmap_resized = cv2.resize(heatmap, (384, 384), interpolation=cv2.INTER_LINEAR)
        
        # 应用颜色映射
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        
        # Otsu阈值（自动确定最佳阈值）
        _, binary_mask_otsu = cv2.threshold(heatmap_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 标准阈值
        threshold_value = int(threshold * 255)
        _, binary_mask_standard = cv2.threshold(heatmap_resized, threshold_value, 255, cv2.THRESH_BINARY)
        
        # 自适应阈值
        binary_mask_adaptive = cv2.adaptiveThreshold(heatmap_resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                     cv2.THRESH_BINARY, 11, 2)
        
        return {
            'heatmap': heatmap_colored,
            'binary_mask_otsu': binary_mask_otsu,
            'binary_mask_standard': binary_mask_standard,
            'binary_mask_adaptive': binary_mask_adaptive,
            'heatmap_gray': heatmap_resized,
            'threshold_value': threshold_value,
            'anomaly_score': np.mean(anomaly_score),
            'anomaly_score_raw': anomaly_score_raw  # 保存原始异常得分用于阈值调节
        }

class DefectDetectionUI(QMainWindow):
    """缺陷检测主界面"""
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.current_image_path = None
        self.current_results = None
        self.threshold = 0.1  # 默认阈值
        
        self.init_ui()
        self.load_models_list()
        
    def init_ui(self):
        """初始化UI界面"""
        self.setWindowTitle("WPFormer自监督缺陷检测系统")
        self.setGeometry(100, 100, 1400, 900)
        
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout()
        
        # 控制面板
        control_group = QGroupBox("控制面板")
        control_layout = QHBoxLayout()
        
        # 加载图像按钮
        self.load_btn = QPushButton("加载图像")
        self.load_btn.clicked.connect(self.load_image)
        control_layout.addWidget(self.load_btn)
        
        # 检测按钮
        self.detect_btn = QPushButton("开始检测")
        self.detect_btn.clicked.connect(self.start_detection)
        self.detect_btn.setEnabled(False)
        control_layout.addWidget(self.detect_btn)
        
        # 阈值调节
        threshold_layout = QVBoxLayout()
        threshold_label = QLabel("阈值调节 (0.01-1.0):")
        threshold_layout.addWidget(threshold_label)
        
        threshold_slider_layout = QHBoxLayout()
        
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(1)  # 0.01 * 100
        self.threshold_slider.setMaximum(100)  # 1.0 * 100
        self.threshold_slider.setValue(10)  # 默认0.1
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        threshold_slider_layout.addWidget(self.threshold_slider)
        
        self.threshold_spinbox = QDoubleSpinBox()
        self.threshold_spinbox.setMinimum(0.01)
        self.threshold_spinbox.setMaximum(1.0)
        self.threshold_spinbox.setSingleStep(0.01)
        self.threshold_spinbox.setValue(0.1)
        self.threshold_spinbox.valueChanged.connect(self.on_threshold_spinbox_changed)
        threshold_slider_layout.addWidget(self.threshold_spinbox)
        
        threshold_layout.addLayout(threshold_slider_layout)
        control_layout.addLayout(threshold_layout)
        
        # 结果显示选择
        result_type_layout = QVBoxLayout()
        result_type_label = QLabel("结果显示:")
        result_type_layout.addWidget(result_type_label)
        
        self.result_combo = QComboBox()
        self.result_combo.addItems(["Otsu阈值", "标准阈值", "自适应阈值", "热力图"])
        self.result_combo.currentTextChanged.connect(self.update_display)
        result_type_layout.addWidget(self.result_combo)
        
        control_layout.addLayout(result_type_layout)
        
        # 模型选择
        model_layout = QVBoxLayout()
        model_label = QLabel("选择模型:")
        model_layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        model_layout.addWidget(self.model_combo)
        
        self.reload_models_btn = QPushButton("刷新模型列表")
        self.reload_models_btn.clicked.connect(self.load_models_list)
        model_layout.addWidget(self.reload_models_btn)
        
        control_layout.addLayout(model_layout)
        
        control_group.setLayout(control_layout)
        main_layout.addWidget(control_group)
        
        # 图像显示区域
        self.image_layout = QHBoxLayout()
        
        # 原始图像显示
        self.original_group = QGroupBox("原始图像")
        original_layout = QVBoxLayout()
        self.original_label = QLabel()
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setMinimumSize(400, 400)
        self.original_label.setStyleSheet("border: 1px solid gray;")
        original_layout.addWidget(self.original_label)
        self.original_group.setLayout(original_layout)
        self.image_layout.addWidget(self.original_group)
        
        # 结果图像显示
        self.result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()
        self.result_label = QLabel()
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setMinimumSize(400, 400)
        self.result_label.setStyleSheet("border: 1px solid gray;")
        result_layout.addWidget(self.result_label)
        
        # 异常得分显示
        self.score_label = QLabel("异常得分: --")
        self.score_label.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.score_label)
        
        self.result_group.setLayout(result_layout)
        self.image_layout.addWidget(self.result_group)
        
        main_layout.addLayout(self.image_layout)
        
        # 状态栏
        self.status_label = QLabel("就绪")
        main_layout.addWidget(self.status_label)
        
        central_widget.setLayout(main_layout)
        
    def load_models_list(self):
        """加载模型列表"""
        self.model_combo.clear()
        
        save_dir = "./save/ESDIs-SOD/"
        if os.path.exists(save_dir):
            model_files = [f for f in os.listdir(save_dir) if f.endswith('.pth')]
            if model_files:
                model_files.sort(reverse=True)  # 按时间倒序排列
                for model_file in model_files:
                    self.model_combo.addItem(model_file)
                
                # 默认选择第一个（最新的）模型
                self.model_combo.setCurrentIndex(0)
                self.load_model()
            else:
                self.status_label.setText("未找到模型文件")
        else:
            self.status_label.setText("模型目录不存在")
    
    def on_model_changed(self, model_name):
        """模型选择改变"""
        if model_name:
            self.load_model()
    
    def load_model(self):
        """加载模型"""
        try:
            model_name = self.model_combo.currentText()
            if not model_name:
                self.status_label.setText("请先选择模型")
                return
            
            model_path = os.path.join("./save/ESDIs-SOD/", model_name)
            
            if not os.path.exists(model_path):
                self.status_label.setText(f"模型文件不存在: {model_path}")
                return
            
            self.model = WPFormer(method="pvt_v2_b2", channel=64)
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            self.model.to(self.device)
            self.model.eval()
            
            self.status_label.setText(f"模型加载成功: {model_name}")
            self.detect_btn.setEnabled(True)
            
        except Exception as e:
            self.status_label.setText(f"模型加载失败: {str(e)}")
            self.detect_btn.setEnabled(False)
            
    def load_image(self):
        """加载图像"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像", "", 
            "图像文件 (*.png *.jpg *.jpeg *.bmp)")
        
        if file_path:
            self.current_image_path = file_path
            
            # 显示原始图像
            pixmap = QPixmap(file_path)
            scaled_pixmap = pixmap.scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.original_label.setPixmap(scaled_pixmap)
            
            self.detect_btn.setEnabled(True)
            self.status_label.setText(f"已加载图像: {os.path.basename(file_path)}")
            
    def start_detection(self):
        """开始检测"""
        if not self.current_image_path or not self.model:
            return
            
        self.status_label.setText("检测中...")
        self.detect_btn.setEnabled(False)
        
        # 启动检测线程
        self.detection_thread = DetectionThread(self.model, self.current_image_path, self.threshold)
        self.detection_thread.device = self.device      
        self.detection_thread.finished.connect(self.on_detection_finished)
        self.detection_thread.start()
        
    def on_detection_finished(self, results):
        """检测完成回调"""
        self.detect_btn.setEnabled(True)
        
        if 'error' in results:
            self.status_label.setText(f"检测失败: {results['error']}")
            return
            
        self.current_results = results
        self.update_display()
        self.status_label.setText(f"检测完成 - 异常得分: {results['anomaly_score']:.4f}")
        
    def update_display(self):
        """更新显示"""
        if not self.current_results:
            return
            
        result_type = self.result_combo.currentText()
        
        if result_type == "Otsu阈值":
            image_data = self.current_results['binary_mask_otsu']
        elif result_type == "标准阈值":
            image_data = self.current_results['binary_mask_standard']
        elif result_type == "自适应阈值":
            image_data = self.current_results['binary_mask_adaptive']
        else:  # 热力图
            image_data = self.current_results['heatmap']
            
        # 转换为QImage并显示
        if len(image_data.shape) == 2:  # 灰度图
            q_image = QImage(image_data.data, image_data.shape[1], image_data.shape[0], 
                           image_data.shape[1], QImage.Format_Grayscale8)
        else:  # 彩色图
            q_image = QImage(image_data.data, image_data.shape[1], image_data.shape[0], 
                           image_data.shape[1] * 3, QImage.Format_BGR888)
            
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.result_label.setPixmap(scaled_pixmap)
        
        # 更新异常得分
        self.score_label.setText(f"异常得分: {self.current_results['anomaly_score']:.4f}")
        
    def on_threshold_changed(self, value):
        """滑块阈值改变"""
        self.threshold = value / 100.0
        self.threshold_spinbox.setValue(self.threshold)
        
        if self.current_results and 'anomaly_score_raw' in self.current_results:
            try:
                # 重新处理结果
                new_results = self.postprocess_results(
                    self.current_results['anomaly_score_raw'],
                    (self.current_results['original_image'].shape[1], self.current_results['original_image'].shape[0]),
                    self.threshold
                )
                new_results['original_image'] = self.current_results['original_image']
                self.current_results.update(new_results)
                self.update_display()
            except Exception as e:
                self.status_label.setText(f"阈值调节错误: {str(e)}")
            
    def on_threshold_spinbox_changed(self, value):
        """数值框阈值改变"""
        self.threshold = value
        self.threshold_slider.setValue(int(value * 100))
        
        if self.current_results and 'anomaly_score_raw' in self.current_results:
            try:
                # 重新处理结果
                new_results = self.postprocess_results(
                    self.current_results['anomaly_score_raw'],
                    (self.current_results['original_image'].shape[1], self.current_results['original_image'].shape[0]),
                    self.threshold
                )
                new_results['original_image'] = self.current_results['original_image']
                self.current_results.update(new_results)
                self.update_display()
            except Exception as e:
                self.status_label.setText(f"阈值调节错误: {str(e)}")
    
    def postprocess_results(self, anomaly_score_raw, original_size, threshold):
        """后处理结果（复制线程中的方法）"""
        # 确保anomaly_score_raw是numpy数组
        if isinstance(anomaly_score_raw, np.ndarray):
            anomaly_score = anomaly_score_raw
        else:
            anomaly_score = np.array(anomaly_score_raw)
        
        # 归一化到0-1
        anomaly_score = (anomaly_score - anomaly_score.min()) / (anomaly_score.max() - anomaly_score.min() + 1e-8)
        
        # 转换为0-255的热力图
        heatmap = (anomaly_score * 255).astype(np.uint8)
        
        # 调整到原始图像尺寸
        if isinstance(original_size, tuple) and len(original_size) == 2:
            heatmap_resized = cv2.resize(heatmap, original_size, interpolation=cv2.INTER_LINEAR)
        else:
            # 如果original_size不是期望的格式，使用默认尺寸
            heatmap_resized = cv2.resize(heatmap, (384, 384), interpolation=cv2.INTER_LINEAR)
        
        # 应用颜色映射
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        
        # Otsu阈值（自动确定最佳阈值）
        _, binary_mask_otsu = cv2.threshold(heatmap_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 标准阈值
        threshold_value = int(threshold * 255)
        _, binary_mask_standard = cv2.threshold(heatmap_resized, threshold_value, 255, cv2.THRESH_BINARY)
        
        # 自适应阈值
        binary_mask_adaptive = cv2.adaptiveThreshold(heatmap_resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                     cv2.THRESH_BINARY, 11, 2)
        
        return {
            'heatmap': heatmap_colored,
            'binary_mask_otsu': binary_mask_otsu,
            'binary_mask_standard': binary_mask_standard,
            'binary_mask_adaptive': binary_mask_adaptive,
            'heatmap_gray': heatmap_resized,
            'threshold_value': threshold_value,
            'anomaly_score': np.mean(anomaly_score)
        }

def main():
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle('Fusion')
    
    window = DefectDetectionUI()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()