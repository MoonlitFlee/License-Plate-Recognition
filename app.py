"""
车牌检测系统 - PyQt5 GUI 应用

基于 license_plate_detector 核心模块构建的图形界面程序。
提供图像加载、参数调节、单张/批量检测、结果可视化等功能。
"""

import sys
import os
import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import (
    QMainWindow, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QSpinBox,
    QGroupBox, QGridLayout, QTabWidget, QTextEdit,
    QProgressBar, QMessageBox, QScrollArea,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

from license_plate_detector import LicensePlateDetector


# ---------------------------------------------------------------------------
#  后台检测线程
# ---------------------------------------------------------------------------

class DetectionThread(QThread):
    finished = pyqtSignal(object, object, object, object, object, object)
    error = pyqtSignal(str)

    def __init__(self, detector: LicensePlateDetector, image_path: str):
        super().__init__()
        self.detector = detector
        self.image_path = image_path

    def run(self) -> None:
        try:
            result, plate, chars, plate_binary, plate_number = self.detector.run(
                self.image_path
            )
            self.finished.emit(
                result, plate, chars, plate_binary, plate_number, self.detector
            )
        except Exception as e:
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
#  自适应图像标签（避免递归 resize）
# ---------------------------------------------------------------------------

class ImageLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 2px solid #ccc;")
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self._resizing = False

    def setPixmap(self, pixmap):
        if pixmap and not pixmap.isNull():
            scaled = pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            super().setPixmap(scaled)

    def resizeEvent(self, event):
        if self._resizing:
            return
        self._resizing = True
        try:
            current = super().pixmap()
            if current and not current.isNull():
                scaled = current.scaled(
                    self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                super().setPixmap(scaled)
        finally:
            self._resizing = False


# ---------------------------------------------------------------------------
#  主窗口
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("车牌检测系统")
        self.setGeometry(100, 100, 1200, 800)

        self.detector = LicensePlateDetector()
        self.current_image_path = None
        self.thread = None

        self._init_ui()

    # ---- UI 初始化 --------------------------------------------------------

    def _init_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setFixedWidth(280)

        self._create_control_panel(left_layout)
        self._create_param_panel(left_layout)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.tab_widget = QTabWidget()
        self._create_result_tab()
        self._create_debug_tab()
        right_layout.addWidget(self.tab_widget)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)

    def _create_control_panel(self, layout: QVBoxLayout) -> None:
        group_box = QGroupBox("控制面板")
        box_layout = QVBoxLayout(group_box)

        self.btn_open = QPushButton("打开图像")
        self.btn_open.clicked.connect(self.open_image)
        box_layout.addWidget(self.btn_open)

        self.btn_detect = QPushButton("开始检测")
        self.btn_detect.clicked.connect(self.start_detection)
        self.btn_detect.setEnabled(False)
        box_layout.addWidget(self.btn_detect)

        self.btn_batch = QPushButton("批量处理")
        self.btn_batch.clicked.connect(self.batch_process)
        box_layout.addWidget(self.btn_batch)

        self.btn_save = QPushButton("保存结果")
        self.btn_save.clicked.connect(self.save_results)
        self.btn_save.setEnabled(False)
        box_layout.addWidget(self.btn_save)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        box_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("状态: 就绪")
        self.status_label.setStyleSheet("color: #666; font-size: 12px;")
        box_layout.addWidget(self.status_label)

        layout.addWidget(group_box)

    def _create_param_panel(self, layout: QVBoxLayout) -> None:
        group_box = QGroupBox("参数设置")
        box_layout = QVBoxLayout(group_box)

        params_grid = QGridLayout()

        params_grid.addWidget(QLabel("Canny低阈值:"), 0, 0)
        self.canny_low_slider = QSlider(Qt.Horizontal)
        self.canny_low_slider.setRange(10, 200)
        self.canny_low_slider.setValue(50)
        self.canny_low_slider.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.canny_low_slider, 0, 1)
        self.canny_low_label = QLabel("50")
        params_grid.addWidget(self.canny_low_label, 0, 2)

        params_grid.addWidget(QLabel("Canny高阈值:"), 1, 0)
        self.canny_high_slider = QSlider(Qt.Horizontal)
        self.canny_high_slider.setRange(50, 300)
        self.canny_high_slider.setValue(150)
        self.canny_high_slider.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.canny_high_slider, 1, 1)
        self.canny_high_label = QLabel("150")
        params_grid.addWidget(self.canny_high_label, 1, 2)

        params_grid.addWidget(QLabel("面积最小值:"), 2, 0)
        self.area_min_spin = QSpinBox()
        self.area_min_spin.setRange(1000, 20000)
        self.area_min_spin.setValue(3000)
        self.area_min_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.area_min_spin, 2, 1)

        params_grid.addWidget(QLabel("面积最大值:"), 3, 0)
        self.area_max_spin = QSpinBox()
        self.area_max_spin.setRange(10000, 200000)
        self.area_max_spin.setValue(80000)
        self.area_max_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.area_max_spin, 3, 1)

        params_grid.addWidget(QLabel("宽高比最小:"), 4, 0)
        self.ar_min_spin = QSpinBox()
        self.ar_min_spin.setRange(10, 50)
        self.ar_min_spin.setValue(30)
        self.ar_min_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.ar_min_spin, 4, 1)

        params_grid.addWidget(QLabel("宽高比最大:"), 5, 0)
        self.ar_max_spin = QSpinBox()
        self.ar_max_spin.setRange(40, 100)
        self.ar_max_spin.setValue(60)
        self.ar_max_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.ar_max_spin, 5, 1)

        box_layout.addLayout(params_grid)
        layout.addWidget(group_box)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        self.log_text.setStyleSheet("font-size: 11px;")
        layout.addWidget(self.log_text)

    def _create_result_tab(self) -> None:
        result_tab = QWidget()
        result_layout = QVBoxLayout(result_tab)

        top_row = QWidget()
        top_layout = QHBoxLayout(top_row)

        self.original_label = ImageLabel()
        self.original_label.setFixedSize(320, 240)
        self.original_label.setText("原始图像")
        top_layout.addWidget(self.original_label)

        self.result_label = ImageLabel()
        self.result_label.setFixedSize(320, 240)
        self.result_label.setText("检测结果")
        top_layout.addWidget(self.result_label)

        self.plate_label = ImageLabel()
        self.plate_label.setFixedSize(200, 60)
        self.plate_label.setText("提取的车牌")
        top_layout.addWidget(self.plate_label)

        result_layout.addWidget(top_row)

        self.chars_layout = QHBoxLayout()
        self.char_labels = []
        for i in range(7):
            label = ImageLabel()
            label.setFixedSize(40, 50)
            label.setText(f"字符{i+1}")
            self.char_labels.append(label)
            self.chars_layout.addWidget(label)
        result_layout.addLayout(self.chars_layout)

        plate_number_layout = QHBoxLayout()
        plate_number_layout.addWidget(QLabel("车牌号:"))
        self.plate_number_label = QLabel("")
        self.plate_number_label.setStyleSheet(
            "font-size: 24px; font-weight: bold; color: #2196F3;"
        )
        self.plate_number_label.setAlignment(Qt.AlignLeft)
        plate_number_layout.addWidget(self.plate_number_label)
        plate_number_layout.addStretch()
        result_layout.addLayout(plate_number_layout)

        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumHeight(100)
        result_layout.addWidget(self.info_text)

        self.tab_widget.addTab(result_tab, "检测结果")

    def _create_debug_tab(self) -> None:
        debug_tab = QScrollArea()
        debug_tab.setWidgetResizable(True)

        debug_widget = QWidget()
        debug_layout = QGridLayout(debug_widget)

        self.debug_labels = {}
        debug_items = [
            ("gray", "灰度图像"),
            ("clahe", "直方图均衡化"),
            ("blurred", "高斯滤波"),
            ("binary", "二值化"),
            ("edges", "边缘检测"),
            ("morphological", "形态学处理"),
            ("plate_binary", "车牌二值化"),
        ]

        for i, (key, title) in enumerate(debug_items):
            label = ImageLabel()
            label.setFixedSize(250, 180)
            label.setText(title)
            self.debug_labels[key] = label
            row, col = divmod(i, 3)
            debug_layout.addWidget(label, row, col)

        debug_tab.setWidget(debug_widget)
        self.tab_widget.addTab(debug_tab, "调试图像")

    # ---- 图像操作 ---------------------------------------------------------

    def open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tiff)",
        )
        if file_path:
            self.current_image_path = file_path
            self._load_image_to_label(file_path, self.original_label)
            self.btn_detect.setEnabled(True)
            self.status_label.setText(f"状态: 已加载 {os.path.basename(file_path)}")
            self._clear_results()

    @staticmethod
    def _load_image_to_label(file_path: str, label: ImageLabel) -> None:
        img = cv2.imread(file_path)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            qimage = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
            label.setPixmap(QPixmap.fromImage(qimage))

    def _clear_results(self) -> None:
        self.result_label.clear()
        self.result_label.setText("检测结果")
        self.plate_label.clear()
        self.plate_label.setText("提取的车牌")
        for i, label in enumerate(self.char_labels):
            label.clear()
            label.setText(f"字符{i+1}")
        self.plate_number_label.setText("")
        self.info_text.clear()
        for label in self.debug_labels.values():
            label.clear()

    # ---- 参数 -------------------------------------------------------------

    def _update_params(self) -> None:
        params = {
            "canny_low": self.canny_low_slider.value(),
            "canny_high": self.canny_high_slider.value(),
            "area_min": self.area_min_spin.value(),
            "area_max": self.area_max_spin.value(),
            "aspect_ratio_min": self.ar_min_spin.value() / 10.0,
            "aspect_ratio_max": self.ar_max_spin.value() / 10.0,
        }
        self.detector.set_params(params)
        self.canny_low_label.setText(str(params["canny_low"]))
        self.canny_high_label.setText(str(params["canny_high"]))

    # ---- 检测 -------------------------------------------------------------

    def start_detection(self) -> None:
        if not self.current_image_path:
            return

        self.btn_detect.setEnabled(False)
        self.status_label.setText("状态: 检测中...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        self.thread = DetectionThread(self.detector, self.current_image_path)
        self.thread.finished.connect(self._on_detection_finished)
        self.thread.error.connect(self._on_detection_error)
        self.thread.start()

    def _on_detection_finished(
        self, result, plate, chars, plate_binary, plate_number, detector
    ) -> None:
        self.progress_bar.setVisible(False)
        self.btn_detect.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.status_label.setText("状态: 检测完成")

        h, w, ch = result.shape
        qimage = QImage(result.data, w, h, ch * w, QImage.Format_RGB888)
        self.result_label.setPixmap(QPixmap.fromImage(qimage))

        self.plate_number_label.setText(plate_number)

        if plate is not None:
            plate_rgb = cv2.cvtColor(plate, cv2.COLOR_GRAY2RGB)
            h, w, ch = plate_rgb.shape
            qplate = QImage(plate_rgb.data, w, h, ch * w, QImage.Format_RGB888)
            self.plate_label.setPixmap(QPixmap.fromImage(qplate))

        for i, char_img in enumerate(chars):
            if i < len(self.char_labels):
                char_rgb = cv2.cvtColor(char_img, cv2.COLOR_GRAY2RGB)
                h, w, ch = char_rgb.shape
                qchar = QImage(char_rgb.data, w, h, ch * w, QImage.Format_RGB888)
                self.char_labels[i].setPixmap(QPixmap.fromImage(qchar))

        info_lines = [f"检测到候选区域: {len(detector.candidates)} 个\n"]
        for i, c in enumerate(detector.candidates):
            info_lines.append(f"候选{i+1}:")
            info_lines.append(f"  位置: ({c['x']}, {c['y']})")
            info_lines.append(f"  尺寸: {c['w']} x {c['h']}")
            info_lines.append(f"  宽高比: {c['aspect_ratio']:.2f}")
            info_lines.append(f"  面积: {c['area']}")
            info_lines.append(f"  矩形度: {c['score']:.2f}\n")
        info_lines.append(f"提取到字符: {len(chars)} 个")
        self.info_text.setText("\n".join(info_lines))

        self.log_text.append(f"检测完成: {os.path.basename(self.current_image_path)}")

        for key, label in self.debug_labels.items():
            if key in detector.debug_images:
                img = detector.debug_images[key]
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                h, w, ch = img.shape
                qimg = QImage(img.data, w, h, ch * w, QImage.Format_RGB888)
                label.setPixmap(QPixmap.fromImage(qimg))

        self.thread = None

    def _on_detection_error(self, error_msg: str) -> None:
        self.progress_bar.setVisible(False)
        self.btn_detect.setEnabled(True)
        self.status_label.setText("状态: 检测失败")
        QMessageBox.critical(self, "错误", f"检测失败: {error_msg}")
        self.log_text.append(f"错误: {error_msg}")
        self.thread = None

    # ---- 保存结果 ---------------------------------------------------------

    def save_results(self) -> None:
        if not hasattr(self.detector, "candidates"):
            QMessageBox.warning(self, "警告", "没有检测结果可保存")
            return

        output_dir = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if not output_dir:
            return

        try:
            result = self.detector.draw_results()
            cv2.imwrite(
                os.path.join(output_dir, "result.jpg"),
                cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
            )

            if hasattr(self.detector, "plate_region") and self.detector.plate_region is not None:
                cv2.imwrite(
                    os.path.join(output_dir, "plate.jpg"),
                    self.detector.plate_region,
                )

            debug_dir = os.path.join(output_dir, "debug")
            os.makedirs(debug_dir, exist_ok=True)
            for name, img in self.detector.debug_images.items():
                cv2.imwrite(os.path.join(debug_dir, f"{name}.png"), img)

            QMessageBox.information(self, "成功", "结果已保存")
            self.log_text.append(f"结果已保存到: {output_dir}")
        except OSError as e:
            QMessageBox.critical(self, "错误", f"保存失败: {e}")

    # ---- 批量处理 ---------------------------------------------------------

    def batch_process(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择多个图像文件", "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp *.tiff)",
        )
        if not files:
            return

        output_dir = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if not output_dir:
            return

        self.status_label.setText("状态: 批量处理中...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(files))

        success_count = 0
        for i, file_path in enumerate(files):
            self.progress_bar.setValue(i + 1)
            filename = os.path.basename(file_path)
            name, ext = os.path.splitext(filename)

            try:
                result, plate, chars, plate_binary, plate_number = self.detector.run(
                    file_path
                )
                cv2.imwrite(
                    os.path.join(output_dir, f"{name}_result{ext}"),
                    cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
                )
                if plate is not None:
                    cv2.imwrite(os.path.join(output_dir, f"{name}_plate.jpg"), plate)
                success_count += 1
                self.log_text.append(f"处理成功: {filename} - {plate_number}")
            except Exception as e:
                self.log_text.append(f"处理失败 {filename}: {e}")

        self.progress_bar.setVisible(False)
        self.status_label.setText(
            f"状态: 批量处理完成 ({success_count}/{len(files)})"
        )
        QMessageBox.information(
            self, "完成",
            f"批量处理完成!\n成功: {success_count}/{len(files)}",
        )


# ---------------------------------------------------------------------------
#  入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
