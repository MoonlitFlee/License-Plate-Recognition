"""
车牌检测系统 - PyQt5 GUI 应用（优化版）

优化内容：
  - 修复 QImage 引用 numpy 数组的生命周期问题（改用 .copy()）
  - 批量处理改为异步线程，不阻塞 UI
  - 宽高比参数改用 QDoubleSpinBox，精度更高
  - 新增"重置参数"按钮
  - 新增百度 OCR 配置对话框
  - 新增颜色定位开关
  - 优化调试面板，增加颜色掩码显示
"""

import sys
import os
import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import (
    QMainWindow, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QDoubleSpinBox,
    QSpinBox, QGroupBox, QGridLayout, QTabWidget, QTextEdit,
    QProgressBar, QMessageBox, QScrollArea, QCheckBox, QDialog,
    QLineEdit, QDialogButtonBox, QFormLayout,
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
#  批量处理线程（异步，不阻塞 UI）
# ---------------------------------------------------------------------------

class BatchThread(QThread):
    progress = pyqtSignal(int, int, str, str)  # current, total, filename, status
    finished = pyqtSignal(int, int)  # success_count, total

    def __init__(self, detector: LicensePlateDetector, files: list, output_dir: str):
        super().__init__()
        self.detector = detector
        self.files = files
        self.output_dir = output_dir

    def run(self) -> None:
        success_count = 0
        for i, file_path in enumerate(self.files):
            filename = os.path.basename(file_path)
            name, ext = os.path.splitext(filename)

            try:
                result, plate, chars, plate_binary, plate_number = self.detector.run(
                    file_path
                )
                cv2.imwrite(
                    os.path.join(self.output_dir, f"{name}_result{ext}"),
                    cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
                )
                if plate is not None:
                    cv2.imwrite(
                        os.path.join(self.output_dir, f"{name}_plate.jpg"), plate
                    )
                success_count += 1
                self.progress.emit(i + 1, len(self.files), filename, f"成功: {plate_number}")
            except Exception as e:
                self.progress.emit(i + 1, len(self.files), filename, f"失败: {e}")

        self.finished.emit(success_count, len(self.files))


# ---------------------------------------------------------------------------
#  百度 OCR 配置对话框
# ---------------------------------------------------------------------------

class BaiduConfigDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("百度 OCR 配置")
        self.setMinimumWidth(400)
        layout = QFormLayout(self)

        self.app_id_edit = QLineEdit()
        self.app_id_edit.setPlaceholderText("替换成自己的 APP_ID")
        layout.addRow("APP_ID:", self.app_id_edit)

        self.api_key_edit = QLineEdit()
        self.api_key_edit.setPlaceholderText("替换成自己的 API_KEY")
        layout.addRow("API_KEY:", self.api_key_edit)

        self.secret_key_edit = QLineEdit()
        self.secret_key_edit.setPlaceholderText("替换成自己的 SECRET_KEY")
        self.secret_key_edit.setEchoMode(QLineEdit.Password)
        layout.addRow("SECRET_KEY:", self.secret_key_edit)

        note = QLabel(
            "提示：请前往百度智能云控制台创建文字识别应用获取密钥。\n"
            "无需额外安装，使用原生 HTTP 请求调用百度 API"
        )
        note.setStyleSheet("color: #888; font-size: 11px;")
        note.setWordWrap(True)
        layout.addRow(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)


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
#  numpy → QPixmap 安全转换（修复生命周期问题）
# ---------------------------------------------------------------------------

def numpy_to_qpixmap(img: np.ndarray) -> QPixmap:
    """将 numpy 数组安全转换为 QPixmap。

    关键：使用 .copy() 确保 QImage 底层数据不被 GC 回收。
    """
    if len(img.shape) == 2:
        # 灰度图 → RGB
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w, ch = img.shape
    # 确保数据连续，并拷贝一份
    img_copy = np.ascontiguousarray(img)
    qimage = QImage(img_copy.data, w, h, ch * w, QImage.Format_RGB888)
    # 必须拷贝，否则 QImage 引用的 numpy 数据可能被回收
    return QPixmap.fromImage(qimage).copy()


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
        self.batch_thread = None

        # 尝试从环境变量自动加载百度 OCR 密钥
        self._auto_init_baidu()

        self._init_ui()

    def _auto_init_baidu(self) -> None:
        """从环境变量读取百度 OCR 密钥并自动初始化。"""
        app_id = os.environ.get("BAIDU_OCR_APP_ID", "")
        api_key = os.environ.get("BAIDU_OCR_API_KEY", "")
        secret_key = os.environ.get("BAIDU_OCR_SECRET_KEY", "")
        if app_id and api_key and secret_key:
            success = self.detector.init_baidu_ocr(app_id, api_key, secret_key)
            if success:
                print("[INFO] 百度 OCR 已从环境变量自动启用")
        # 未配置环境变量时静默跳过，用户可通过 GUI 手动配置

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

        # Canny 低阈值
        params_grid.addWidget(QLabel("Canny低阈值:"), 0, 0)
        self.canny_low_slider = QSlider(Qt.Horizontal)
        self.canny_low_slider.setRange(10, 200)
        self.canny_low_slider.setValue(50)
        self.canny_low_slider.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.canny_low_slider, 0, 1)
        self.canny_low_label = QLabel("50")
        params_grid.addWidget(self.canny_low_label, 0, 2)

        # Canny 高阈值
        params_grid.addWidget(QLabel("Canny高阈值:"), 1, 0)
        self.canny_high_slider = QSlider(Qt.Horizontal)
        self.canny_high_slider.setRange(50, 300)
        self.canny_high_slider.setValue(150)
        self.canny_high_slider.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.canny_high_slider, 1, 1)
        self.canny_high_label = QLabel("150")
        params_grid.addWidget(self.canny_high_label, 1, 2)

        # 面积最小值
        params_grid.addWidget(QLabel("面积最小值:"), 2, 0)
        self.area_min_spin = QSpinBox()
        self.area_min_spin.setRange(500, 20000)
        self.area_min_spin.setValue(1500)
        self.area_min_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.area_min_spin, 2, 1)

        # 面积最大值
        params_grid.addWidget(QLabel("面积最大值:"), 3, 0)
        self.area_max_spin = QSpinBox()
        self.area_max_spin.setRange(10000, 500000)
        self.area_max_spin.setValue(100000)
        self.area_max_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.area_max_spin, 3, 1)

        # 宽高比最小值（改用 QDoubleSpinBox）
        params_grid.addWidget(QLabel("宽高比最小:"), 4, 0)
        self.ar_min_spin = QDoubleSpinBox()
        self.ar_min_spin.setRange(1.0, 5.0)
        self.ar_min_spin.setSingleStep(0.1)
        self.ar_min_spin.setValue(2.5)
        self.ar_min_spin.setDecimals(1)
        self.ar_min_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.ar_min_spin, 4, 1)

        # 宽高比最大值（改用 QDoubleSpinBox）
        params_grid.addWidget(QLabel("宽高比最大:"), 5, 0)
        self.ar_max_spin = QDoubleSpinBox()
        self.ar_max_spin.setRange(3.0, 10.0)
        self.ar_max_spin.setSingleStep(0.1)
        self.ar_max_spin.setValue(5.5)
        self.ar_max_spin.setDecimals(1)
        self.ar_max_spin.valueChanged.connect(self._update_params)
        params_grid.addWidget(self.ar_max_spin, 5, 1)

        box_layout.addLayout(params_grid)

        # 开关选项
        options_layout = QHBoxLayout()
        self.cb_color = QCheckBox("颜色定位")
        self.cb_color.setChecked(True)
        self.cb_color.stateChanged.connect(self._update_params)
        options_layout.addWidget(self.cb_color)

        self.cb_texture = QCheckBox("纹理分析")
        self.cb_texture.setChecked(True)
        self.cb_texture.stateChanged.connect(self._update_params)
        options_layout.addWidget(self.cb_texture)
        box_layout.addLayout(options_layout)

        # 按钮行
        btn_layout = QHBoxLayout()
        self.btn_reset = QPushButton("重置参数")
        self.btn_reset.clicked.connect(self._reset_params)
        btn_layout.addWidget(self.btn_reset)

        self.btn_baidu = QPushButton("百度OCR配置")
        self.btn_baidu.clicked.connect(self._config_baidu)
        btn_layout.addWidget(self.btn_baidu)
        box_layout.addLayout(btn_layout)

        layout.addWidget(group_box)

        # 日志
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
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
            label.setText(f"字符{i + 1}")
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
            ("color_mask", "颜色掩码"),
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
            label.setPixmap(numpy_to_qpixmap(img_rgb))

    def _clear_results(self) -> None:
        self.result_label.clear()
        self.result_label.setText("检测结果")
        self.plate_label.clear()
        self.plate_label.setText("提取的车牌")
        for i, label in enumerate(self.char_labels):
            label.clear()
            label.setText(f"字符{i + 1}")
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
            "aspect_ratio_min": self.ar_min_spin.value(),
            "aspect_ratio_max": self.ar_max_spin.value(),
            "use_color_detect": self.cb_color.isChecked(),
            "use_texture": self.cb_texture.isChecked(),
        }
        self.detector.set_params(params)
        self.canny_low_label.setText(str(params["canny_low"]))
        self.canny_high_label.setText(str(params["canny_high"]))

    def _reset_params(self) -> None:
        """重置所有参数为默认值。"""
        self.detector.reset_params()
        p = self.detector.params

        self.canny_low_slider.setValue(p["canny_low"])
        self.canny_high_slider.setValue(p["canny_high"])
        self.area_min_spin.setValue(p["area_min"])
        self.area_max_spin.setValue(p["area_max"])
        self.ar_min_spin.setValue(p["aspect_ratio_min"])
        self.ar_max_spin.setValue(p["aspect_ratio_max"])
        self.cb_color.setChecked(p.get("use_color_detect", True))
        self.cb_texture.setChecked(p.get("use_texture", True))

        self.log_text.append("参数已重置为默认值")

    def _config_baidu(self) -> None:
        """打开百度 OCR 配置对话框。"""
        dialog = BaiduConfigDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            app_id = dialog.app_id_edit.text().strip()
            api_key = dialog.api_key_edit.text().strip()
            secret_key = dialog.secret_key_edit.text().strip()

            if app_id and api_key and secret_key:
                success = self.detector.init_baidu_ocr(app_id, api_key, secret_key)
                if success:
                    self.log_text.append("百度 OCR 配置成功")
                    QMessageBox.information(self, "成功", "百度 OCR 已启用")
                else:
                    self.log_text.append("百度 OCR 配置失败：请检查密钥和网络连接")
                    QMessageBox.warning(
                        self, "失败",
                        "百度 OCR 配置失败\n请检查：\n1. 密钥是否正确\n2. 网络连接是否正常",
                    )
            else:
                QMessageBox.warning(self, "提示", "请填写完整的密钥信息")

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

        # 使用安全的 numpy_to_qpixmap 转换
        self.result_label.setPixmap(numpy_to_qpixmap(result))
        self.plate_number_label.setText(plate_number)

        if plate is not None:
            self.plate_label.setPixmap(numpy_to_qpixmap(plate))

        for i, char_img in enumerate(chars):
            if i < len(self.char_labels):
                self.char_labels[i].setPixmap(numpy_to_qpixmap(char_img))

        # 候选区域信息
        info_lines = [f"检测到候选区域: {len(detector.candidates)} 个\n"]
        for i, c in enumerate(detector.candidates):
            info_lines.append(f"候选{i + 1}:")
            info_lines.append(f"  位置: ({c['x']}, {c['y']})")
            info_lines.append(f"  尺寸: {c['w']} x {c['h']}")
            info_lines.append(f"  宽高比: {c['aspect_ratio']:.2f}")
            info_lines.append(f"  面积: {c['area']}")
            info_lines.append(f"  矩形度: {c['score']:.2f}\n")
        info_lines.append(f"提取到字符: {len(chars)} 个")
        self.info_text.setText("\n".join(info_lines))

        self.log_text.append(f"检测完成: {os.path.basename(self.current_image_path)}")

        # 调试图像
        for key, label in self.debug_labels.items():
            if key in detector.debug_images:
                label.setPixmap(numpy_to_qpixmap(detector.debug_images[key]))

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

    # ---- 批量处理（异步线程） ----------------------------------------------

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
        self.btn_batch.setEnabled(False)

        self.batch_thread = BatchThread(self.detector, files, output_dir)
        self.batch_thread.progress.connect(self._on_batch_progress)
        self.batch_thread.finished.connect(self._on_batch_finished)
        self.batch_thread.start()

    def _on_batch_progress(self, current: int, total: int, filename: str, status: str) -> None:
        self.progress_bar.setValue(current)
        self.log_text.append(f"[{current}/{total}] {filename} - {status}")

    def _on_batch_finished(self, success_count: int, total: int) -> None:
        self.progress_bar.setVisible(False)
        self.btn_batch.setEnabled(True)
        self.status_label.setText(f"状态: 批量处理完成 ({success_count}/{total})")
        QMessageBox.information(
            self, "完成",
            f"批量处理完成!\n成功: {success_count}/{total}",
        )
        self.batch_thread = None


# ---------------------------------------------------------------------------
#  入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
