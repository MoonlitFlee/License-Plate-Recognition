"""
车牌检测与识别核心模块（优化版）

优化内容：
  - 合并 find_license_plate / find_license_plate_enhanced 为统一函数，消除重复代码
  - 新增基于 HSV 颜色空间的车牌颜色定位（蓝底/黄底/绿底）
  - 集成百度 OCR API 作为主要识别方式，保留 Tesseract + 规则识别作为备选
  - 采用垂直投影法分割字符（参考课程代码）
  - 修复多尺度检测状态污染问题
  - 修复 _validate_plate_format 逻辑错误
  - 修复 segment_characters 固定宽度回退时 y 坐标丢失
  - 增强日志和错误处理

可用于 GUI（app.py 导入）或直接命令行调用。
"""

import os
import sys
import time
import logging
import argparse
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tesseract OCR（可选依赖）
# ---------------------------------------------------------------------------
try:
    import pytesseract

    TESSERACT_AVAILABLE = True
    if os.name == "nt":
        for p in [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Tesseract-OCR\tesseract.exe",
        ]:
            if os.path.exists(p):
                pytesseract.pytesseract.tesseract_cmd = p
                break
except ImportError:
    TESSERACT_AVAILABLE = False

# ---------------------------------------------------------------------------
# 百度 OCR（原生 HTTP 实现，无需 SDK）
# ---------------------------------------------------------------------------
import base64
import hashlib
import json
import urllib.request
import urllib.parse


class BaiduOCRClient:
    """百度 OCR 车牌识别客户端（原生 HTTP 实现）。"""

    API_URL = "https://aip.baidubce.com/rest/2.0/ocr/v1/license_plate"

    def __init__(self, app_id: str, api_key: str, secret_key: str):
        self.app_id = app_id
        self.api_key = api_key
        self.secret_key = secret_key
        self._access_token: Optional[str] = None

    def _get_access_token(self) -> Optional[str]:
        """获取百度 API 访问令牌。"""
        if self._access_token:
            return self._access_token

        url = "https://aip.baidubce.com/oauth/2.0/token"
        params = {
            "grant_type": "client_credentials",
            "client_id": self.api_key,
            "client_secret": self.secret_key,
        }

        try:
            data = urllib.parse.urlencode(params).encode("utf-8")
            req = urllib.request.Request(url, data=data, method="POST")
            req.add_header("Content-Type", "application/x-www-form-urlencoded")

            with urllib.request.urlopen(req, timeout=10) as response:
                result = json.loads(response.read().decode("utf-8"))
                self._access_token = result.get("access_token")
                return self._access_token
        except Exception as e:
            print(f"[ERROR] 获取百度 access_token 失败: {e}")
            return None

    def license_plate(self, image_data: bytes) -> dict:
        """识别车牌。

        Args:
            image_data: 图像二进制数据

        Returns:
            百度 API 返回的 JSON 结果
        """
        access_token = self._get_access_token()
        if not access_token:
            return {"error_msg": "无法获取 access_token"}

        url = f"{self.API_URL}?access_token={access_token}"

        # Base64 编码图像
        img_base64 = base64.b64encode(image_data).decode("utf-8")
        params = {"image": img_base64}
        data = urllib.parse.urlencode(params).encode("utf-8")

        try:
            req = urllib.request.Request(url, data=data, method="POST")
            req.add_header("Content-Type", "application/x-www-form-urlencoded")

            with urllib.request.urlopen(req, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as e:
            return {"error_msg": f"请求失败: {e}"}

# ---------------------------------------------------------------------------
# 中国省份简称
# ---------------------------------------------------------------------------
PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"


class LicensePlateDetector:
    """车牌检测与识别器（优化版）。

    同时支持 GUI（app.py）和 CLI（本文件 __main__）两种使用方式。
    """

    def __init__(self, verbose: bool = False):
        # ---- 默认参数 ----
        self.default_params: Dict[str, Any] = {
            "gaussian_kernel": (5, 5),
            "canny_low": 50,
            "canny_high": 150,
            "morph_kernel_close": (17, 9),   # 课程推荐值
            "morph_kernel_open": (3, 3),
            "aspect_ratio_min": 2.5,
            "aspect_ratio_max": 5.5,
            "area_min": 1500,
            "area_max": 100000,
            "plate_width": 140,
            "plate_height": 35,
            "char_width": 20,
            "char_height": 30,
            "use_color_detect": True,         # 是否启用颜色定位
            "use_texture": True,              # 是否启用纹理分析
        }
        self.params: Dict[str, Any] = dict(self.default_params)

        # ---- 调试图像 ----
        self.debug_images: Dict[str, np.ndarray] = {}

        # ---- 百度 OCR 客户端（延迟初始化） ----
        self._baidu_client: Optional[Any] = None

        # ---- 日志 ----
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG if verbose else logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter(
                    "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
                )
            )
            self.logger.addHandler(handler)

    # =========================================================================
    #  百度 OCR 配置（原生 HTTP 实现）
    # =========================================================================

    def init_baidu_ocr(
        self, app_id: str, api_key: str, secret_key: str
    ) -> bool:
        """初始化百度 OCR 客户端。

        密钥请通过以下方式提供（任选一种）：
          - GUI：点击「百度OCR配置」按钮输入
          - CLI：--baidu-app-id / --baidu-api-key / --baidu-secret-key
          - 环境变量：BAIDU_OCR_APP_ID / BAIDU_OCR_API_KEY / BAIDU_OCR_SECRET_KEY
          - .env 文件：在项目根目录创建 .env 文件写入上述变量
        """
        try:
            self._baidu_client = BaiduOCRClient(app_id, api_key, secret_key)
            # 测试获取 access_token
            token = self._baidu_client._get_access_token()
            if token:
                self.logger.info("百度 OCR 客户端初始化成功")
                return True
            else:
                self.logger.error("百度 OCR 初始化失败：无法获取 access_token")
                self._baidu_client = None
                return False
        except Exception as e:
            self.logger.error("百度 OCR 初始化失败: %s", e)
            return False

    @property
    def baidu_ready(self) -> bool:
        return self._baidu_client is not None

    # =========================================================================
    #  参数管理
    # =========================================================================

    def set_params(self, params: Dict[str, Any]) -> None:
        """从 GUI 滑块热更新检测参数。"""
        self.params.update(params)

    def reset_params(self) -> None:
        """重置为默认参数。"""
        self.params = dict(self.default_params)

    # =========================================================================
    #  图像加载
    # =========================================================================

    def load_image(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        self.img_original = img
        self.img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.logger.info("加载图像: %s 尺寸: %s", image_path, img.shape)
        return img

    # =========================================================================
    #  预处理
    # =========================================================================

    def preprocess_image(self):
        """灰度化 → CLAHE → 高斯滤波 → 二值化。"""
        gray = cv2.cvtColor(self.img_original, cv2.COLOR_BGR2GRAY)
        self.debug_images["gray"] = gray

        # CLAHE 直方图均衡化（增强对比度）
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        self.debug_images["clahe"] = gray

        # 高斯滤波去噪
        blurred = cv2.GaussianBlur(gray, self.params["gaussian_kernel"], 0)
        self.debug_images["blurred"] = blurred

        # 自适应阈值二值化
        binary = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2,
        )
        self.debug_images["binary"] = binary

        self.gray = gray
        self.blurred = blurred
        self.binary = binary
        self.logger.info("预处理完成")
        return gray, blurred, binary

    # =========================================================================
    #  颜色定位（新增）
    # =========================================================================

    def color_based_detect(self) -> Optional[Tuple[int, int, int, int]]:
        """基于 HSV 颜色空间定位车牌区域。

        支持蓝底白字（小型车）、黄底黑字（大型车）、绿底黑字（新能源）。
        返回 (x, y, w, h) 或 None。
        """
        if not self.params.get("use_color_detect", True):
            return None

        hsv = cv2.cvtColor(self.img_original, cv2.COLOR_BGR2HSV)

        # 蓝色车牌范围 (H: 100-130, S: 80-255, V: 80-255)
        lower_blue = np.array([100, 80, 80])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        # 黄色车牌范围 (H: 15-35, S: 80-255, V: 80-255)
        lower_yellow = np.array([15, 80, 80])
        upper_yellow = np.array([35, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 绿色车牌范围 (H: 35-85, S: 60-255, V: 60-255)
        lower_green = np.array([35, 60, 60])
        upper_green = np.array([85, 255, 255])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)

        # 合并所有颜色掩码
        mask = mask_blue | mask_yellow | mask_green
        self.debug_images["color_mask"] = mask

        # 形态学处理去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_rect = None
        best_score = 0

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)

            if h < 15 or w < 50:
                continue

            aspect_ratio = w / max(h, 1)
            if not (2.0 < aspect_ratio < 6.0):
                continue

            if not (self.params["area_min"] < area < self.params["area_max"]):
                continue

            rect_area = w * h
            rect_score = area / rect_area if rect_area > 0 else 0

            # 越接近标准宽高比 3.14 分数越高
            score = rect_score * (1.0 - abs(aspect_ratio - 3.14) / 3.14)

            if score > best_score:
                best_score = score
                best_rect = (x, y, w, h)

        if best_rect is not None:
            self.logger.info("颜色定位成功: %s", best_rect)
        return best_rect

    # =========================================================================
    #  边缘检测
    # =========================================================================

    def edge_detection(self) -> np.ndarray:
        edges = cv2.Canny(
            self.blurred,
            self.params["canny_low"],
            self.params["canny_high"],
        )
        self.debug_images["edges"] = edges
        self.edges = edges
        self.logger.info("边缘检测完成, 边缘像素: %d", np.count_nonzero(edges))
        return edges

    # =========================================================================
    #  形态学处理
    # =========================================================================

    def morphological_processing(self) -> np.ndarray:
        """闭运算（连接边缘） + 开运算（去除噪声）。"""
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_RECT, self.params["morph_kernel_close"]
        )
        closed = cv2.morphologyEx(
            self.edges, cv2.MORPH_CLOSE, kernel_close, iterations=1
        )

        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_RECT, self.params["morph_kernel_open"]
        )
        opened = cv2.morphologyEx(
            closed, cv2.MORPH_OPEN, kernel_open, iterations=1
        )

        self.debug_images["morphological"] = opened
        self.morph_result = opened
        self.logger.info("形态学处理完成")
        return opened

    # =========================================================================
    #  车牌定位（统一函数，合并原基础版 + 增强版）
    # =========================================================================

    def find_license_plate(self) -> List[Dict[str, Any]]:
        """统一的车牌定位函数。

        筛选条件：
          1. 宽高比约束
          2. 面积约束
          3. 矩形度（轮廓面积 / 外接矩形面积）
          4. 凸包实心度
          5. 最小尺寸
          6. 垂直位置约束（排除太靠上/下的区域）
          7. [可选] 纹理分析（Sobel 梯度方差）
        """
        contours, _ = cv2.findContours(
            self.morph_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: List[Dict[str, Any]] = []

        use_texture = self.params.get("use_texture", True)

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            aspect_ratio = w / max(h, 1)

            # 1. 宽高比
            if not (
                self.params["aspect_ratio_min"]
                < aspect_ratio
                < self.params["aspect_ratio_max"]
            ):
                continue
            # 2. 面积
            if not (self.params["area_min"] < area < self.params["area_max"]):
                continue

            rect_area = w * h
            # 3. 矩形度
            rect_score = area / rect_area if rect_area > 0 else 0
            if rect_score < 0.5:
                continue

            # 4. 凸包实心度
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < 0.6:
                continue

            # 5. 最小尺寸
            if h < 20 or w < 60:
                continue

            # 6. 垂直位置
            img_height = self.img_original.shape[0]
            if y < img_height * 0.05 or y > img_height * 0.95:
                continue

            # 7. 纹理特征（可选）
            texture_score = 0.0
            if use_texture:
                plate_roi = self.gray[y : y + h, x : x + w]
                if plate_roi.size > 0:
                    sx = cv2.Sobel(plate_roi, cv2.CV_64F, 1, 0, ksize=3)
                    sy = cv2.Sobel(plate_roi, cv2.CV_64F, 0, 1, ksize=3)
                    texture_score = float(np.var(np.sqrt(sx ** 2 + sy ** 2)))
                if texture_score < 100:
                    continue

            candidates.append(
                {
                    "x": x, "y": y, "w": w, "h": h,
                    "aspect_ratio": aspect_ratio,
                    "area": area,
                    "score": rect_score,
                    "solidity": solidity,
                    "texture_score": texture_score,
                    "contour": cnt,
                }
            )

        # 排序：纹理分高 + 宽高比接近标准 + 矩形度高 → 排前面
        candidates.sort(
            key=lambda c: (
                c["texture_score"],
                -(c["aspect_ratio"] - 3.14) ** 2,
                c["score"],
                c["solidity"],
            ),
            reverse=True,
        )
        self.candidates = candidates[:5]
        self.logger.info("定位到 %d 个候选区域", len(self.candidates))
        return self.candidates

    # =========================================================================
    #  车牌区域提取
    # =========================================================================

    def extract_plate_region(self) -> Optional[np.ndarray]:
        if not self.candidates:
            self.logger.warning("没有候选区域")
            return None

        best = self.candidates[0]
        x, y, w, h = best["x"], best["y"], best["w"], best["h"]

        # 加一点 padding
        padding = 4
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(self.img_original.shape[1] - x, w + padding * 2)
        h = min(self.img_original.shape[0] - y, h + padding * 2)

        plate = cv2.cvtColor(
            self.img_original[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY
        )
        plate = cv2.resize(
            plate, (self.params["plate_width"], self.params["plate_height"])
        )

        self.debug_images["plate_region"] = plate
        self.plate_region = plate
        self.logger.info("车牌区域已提取")
        return plate

    # =========================================================================
    #  字符分割（垂直投影法，参考课程代码）
    # =========================================================================

    def segment_characters(self):
        """基于垂直投影分割字符。

        流程：
          1. 车牌区域灰度化 + 二值化
          2. 形态学闭运算连接断裂笔画
          3. 垂直投影统计每列白色像素数
          4. 根据波谷分割字符
          5. 过滤异常宽度的候选框
        """
        if not hasattr(self, "plate_region") or self.plate_region is None:
            return [], None, []

        plate = self.plate_region

        # 二值化
        ret, binary = cv2.threshold(plate, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 确保字符为白色、背景为黑色
        white_ratio = np.count_nonzero(binary) / binary.size
        if white_ratio > 0.5:
            binary = 255 - binary

        # 形态学闭运算（水平方向连接断裂笔画）
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        self.debug_images["plate_binary"] = closed

        # 垂直投影
        vertical_proj = np.sum(closed == 255, axis=0)

        # 动态阈值：最大投影值的 5% 作为波谷判定线
        thresh_val = max(vertical_proj) * 0.05

        # 分割字符
        char_boxes: List[Tuple[int, int]] = []
        start = None
        for i, val in enumerate(vertical_proj):
            if val > thresh_val and start is None:
                start = i
            elif val <= thresh_val and start is not None:
                char_boxes.append((start, i))
                start = None
        if start is not None:
            char_boxes.append((start, len(vertical_proj) - 1))

        # 过滤异常宽度（过窄或过宽）
        if char_boxes:
            widths = [r - l for l, r in char_boxes]
            avg_width = np.mean(widths)
            char_boxes = [
                (l, r)
                for l, r in char_boxes
                if 0.3 * avg_width < (r - l) < 2.5 * avg_width
            ]

        # 如果分割数量不合理，回退到固定宽度分割
        if len(char_boxes) < 5 or len(char_boxes) > 9:
            char_boxes = self._fixed_width_segment(closed)

        # 提取字符图像
        character_images = []
        char_texts = []
        for idx, (l, r) in enumerate(char_boxes[:7]):
            char_img = closed[:, l:r]
            char_img = self._normalize_char(char_img)
            character_images.append(char_img)
            ch, conf = self._recognize_char(char_img, idx)
            char_texts.append((ch, float(conf)))

        self.logger.info("分割出 %d 个字符", len(character_images))
        return character_images, closed, char_texts

    def _fixed_width_segment(
        self, binary: np.ndarray
    ) -> List[Tuple[int, int]]:
        """固定宽度等分分割（回退方案）。"""
        total_w = binary.shape[1]
        char_w = total_w // 7
        rem = total_w % 7
        chars: List[Tuple[int, int]] = []
        start = 0
        for i in range(7):
            end = start + char_w + (1 if i < rem else 0)
            if end <= total_w:
                chars.append((start, end))
                start = end
        return chars

    def _normalize_char(self, char_img: np.ndarray) -> np.ndarray:
        """归一化字符图像：去噪、二值化、居中、缩放。"""
        if len(char_img.shape) != 2:
            char_img = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)

        # 中值滤波去噪
        char_img = cv2.medianBlur(char_img, 3)

        # OTSU 二值化
        _, th = cv2.threshold(
            char_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # 确保黑底白字
        white_ratio = np.count_nonzero(th) / th.size
        if white_ratio < 0.5:
            th = 255 - th

        # 裁剪到字符边界
        contours, _ = cv2.findContours(
            th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            areas = [cv2.contourArea(c) for c in contours]
            max_idx = int(np.argmax(areas))
            x, y, w, h = cv2.boundingRect(contours[max_idx])
            th = th[y : y + h, x : x + w]

        # 居中填充为正方形
        rows, cols = th.shape
        max_dim = max(rows, cols, 1)
        pad_t = (max_dim - rows) // 2
        pad_b = max_dim - rows - pad_t
        pad_l = (max_dim - cols) // 2
        pad_r = max_dim - cols - pad_l
        th = cv2.copyMakeBorder(
            th, pad_t, pad_b, pad_l, pad_r,
            cv2.BORDER_CONSTANT, value=0,
        )

        # 缩放到标准尺寸
        th = cv2.resize(
            th,
            (self.params["char_width"], self.params["char_height"]),
            interpolation=cv2.INTER_AREA,
        )

        # 闭运算填补小孔
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
        return th

    # =========================================================================
    #  字符识别（规则识别，简化版 — 主要由百度/Tesseract 接管）
    # =========================================================================

    def _recognize_char(
        self, char_img: np.ndarray, position: int = 0
    ) -> Tuple[str, float]:
        """基于简单规则的字符识别（作为兜底方案）。

        position: 0=省份汉字, 1=字母, 2=分隔符, 3+=字母或数字
        """
        rows, cols = char_img.shape
        char_proc = cv2.copyMakeBorder(
            char_img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0
        )
        rows, cols = char_proc.shape

        total = rows * cols
        black = np.count_nonzero(char_proc)
        density = black / total if total > 0 else 0

        if density < 0.03 or density > 0.95:
            return ("#", 0.0)

        # 分隔符位置直接返回
        if position == 2:
            return ("·", 0.5)

        # 尝试 Tesseract
        if TESSERACT_AVAILABLE:
            try:
                scale = max(1, 64 // max(rows, cols))
                ocr_img = cv2.resize(
                    char_proc,
                    (cols * scale, rows * scale),
                    interpolation=cv2.INTER_CUBIC,
                )
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                ocr_img = clahe.apply(ocr_img)
                _, ocr_img = cv2.threshold(
                    ocr_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                if position == 0:
                    txt = pytesseract.image_to_string(
                        ocr_img, config="--oem 3 --psm 10", lang="chi_sim"
                    )
                else:
                    whitelist = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
                    config = (
                        f"--oem 3 --psm 10 "
                        f"-c tessedit_char_whitelist={whitelist}"
                    )
                    txt = pytesseract.image_to_string(
                        ocr_img, config=config, lang="eng"
                    )
                    txt = txt.strip().upper()

                txt = txt.strip()
                if txt and txt[0] != " ":
                    return (txt[0], 0.6)
            except Exception:
                pass

        # 规则兜底
        if position == 0:
            return ("?", 0.2)
        elif position == 1:
            return self._rule_letter(char_proc, density)
        else:
            return self._rule_alphanumeric(char_proc, density)

    def _rule_letter(
        self, char_img: np.ndarray, density: float
    ) -> Tuple[str, float]:
        rows, cols = char_img.shape
        char_inv = 255 - char_img
        contours2, _ = cv2.findContours(
            char_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        has_hole = any(cv2.contourArea(c) > 8 for c in contours2)

        if has_hole:
            return ("D", 0.3)

        mid = char_img[3 : rows - 3, 3 : cols - 3]
        md = np.count_nonzero(mid) / mid.size if mid.size > 0 else 0

        top_half = char_img[: rows // 2, :]
        bottom_half = char_img[rows // 2 :, :]
        td = np.count_nonzero(top_half) / top_half.size
        bd = np.count_nonzero(bottom_half) / bottom_half.size

        left_r = char_img[:, : cols // 3]
        right_r = char_img[:, 2 * cols // 3 :]
        ld = np.count_nonzero(left_r) / left_r.size
        rd = np.count_nonzero(right_r) / right_r.size

        if ld > 0.35 and rd < 0.15:
            return ("L", 0.3)
        if md < 0.08:
            return ("T", 0.3)
        if density > 0.5:
            return ("Z" if bd > td else "X", 0.25)
        return ("K", 0.2)

    def _rule_alphanumeric(
        self, char_img: np.ndarray, density: float
    ) -> Tuple[str, float]:
        rows, cols = char_img.shape
        char_inv = 255 - char_img
        contours2, _ = cv2.findContours(
            char_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        has_hole = any(cv2.contourArea(c) > 8 for c in contours2)

        if has_hole:
            top_half = char_img[: rows // 2, :]
            bottom_half = char_img[rows // 2 :, :]
            td = np.count_nonzero(top_half) / top_half.size
            bd = np.count_nonzero(bottom_half) / bottom_half.size
            if bd > td * 1.2:
                return ("6", 0.3)
            if td > bd * 1.2:
                return ("8", 0.3)
            return ("0", 0.3)

        left_r = char_img[:, : cols // 3]
        right_r = char_img[:, 2 * cols // 3 :]
        ld = np.count_nonzero(left_r) / left_r.size
        rd = np.count_nonzero(right_r) / right_r.size

        if ld > 0.35 and rd < 0.12:
            return ("1", 0.4)

        mid_r = char_img[:, cols // 3 : 2 * cols // 3]
        md = np.count_nonzero(mid_r) / mid_r.size
        if md < 0.06:
            return ("7", 0.3)

        return ("8", 0.2)

    # =========================================================================
    #  百度 OCR 整牌识别
    # =========================================================================

    def recognize_plate_baidu(
        self, image_path: str
    ) -> Optional[Dict[str, str]]:
        """调用百度 OCR licensePlate 接口识别整张车牌图。

        Returns:
            {"number": "京A12345", "color": "blue"} 或 None
        """
        if not self.baidu_ready:
            return None
        try:
            with open(image_path, "rb") as fp:
                image_data = fp.read()
            result = self._baidu_client.license_plate(image_data)
            if "words_result" in result:
                return {
                    "number": result["words_result"]["number"],
                    "color": result["words_result"]["color"],
                }
            else:
                self.logger.warning(
                    "百度 OCR 返回无结果: %s",
                    result.get("error_msg", "未知错误"),
                )
                return None
        except Exception as e:
            self.logger.error("百度 OCR 调用失败: %s", e)
            return None

    def recognize_plate_baidu_region(
        self, plate_region: np.ndarray
    ) -> Optional[Dict[str, str]]:
        """用百度 OCR 识别裁剪后的车牌区域图像。"""
        if not self.baidu_ready or plate_region is None:
            return None
        try:
            # 编码为 JPEG 字节
            success, encoded = cv2.imencode(".jpg", plate_region)
            if not success:
                return None
            image_data = encoded.tobytes()
            result = self._baidu_client.license_plate(image_data)
            if "words_result" in result:
                return {
                    "number": result["words_result"]["number"],
                    "color": result["words_result"]["color"],
                }
            return None
        except Exception as e:
            self.logger.error("百度 OCR 区域识别失败: %s", e)
            return None

    # =========================================================================
    #  Tesseract 全牌识别
    # =========================================================================

    def recognize_plate_tesseract(
        self, plate_region: Optional[np.ndarray]
    ) -> Optional[str]:
        if not TESSERACT_AVAILABLE or plate_region is None:
            return None

        try:
            h, w = plate_region.shape
            if w < 200:
                scale = 200 / w
                plate_region = cv2.resize(
                    plate_region,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_CUBIC,
                )

            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            plate_region = clahe.apply(plate_region)

            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            plate_region = cv2.filter2D(plate_region, -1, kernel)

            whitelist = (
                f"ABCDEFGHJKLMNPQRSTUVWXYZ0123456789{PROVINCES}"
            )
            custom_config = (
                f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
            )
            text = pytesseract.image_to_string(
                plate_region, config=custom_config, lang="chi_sim+eng"
            )
            text = (
                text.strip().replace(" ", "").replace("\n", "").replace("·", "")
            )

            if self._validate_plate_format(text):
                return text

            for psm in [8, 6]:
                config_alt = (
                    f"--oem 3 --psm {psm} "
                    f"-c tessedit_char_whitelist={whitelist}"
                )
                text_alt = pytesseract.image_to_string(
                    plate_region, config=config_alt, lang="chi_sim+eng"
                )
                text_alt = (
                    text_alt.strip()
                    .replace(" ", "")
                    .replace("\n", "")
                    .replace("·", "")
                )
                if self._validate_plate_format(text_alt):
                    return text_alt

            return text if len(text) >= 6 else None
        except Exception:
            return None

    def _validate_plate_format(self, text: str) -> bool:
        """验证车牌号格式：首字为省份简称，后续为字母数字。"""
        if not text or len(text) < 7:
            return False
        if text[0] not in PROVINCES:
            return False
        valid_chars = set("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
        for ch in text[1:]:
            if ch not in valid_chars:
                return False
        return True

    # =========================================================================
    #  综合识别策略
    # =========================================================================

    def recognize_plate(
        self, char_texts, plate_region=None, image_path=None
    ) -> str:
        """综合识别策略：百度 OCR → Tesseract → 规则识别。

        优先级：百度 OCR（整图/区域）> Tesseract > 规则识别
        """
        # 1. 百度 OCR（整图识别 — 最准确）
        baidu_result = None
        if image_path and self.baidu_ready:
            baidu_result = self.recognize_plate_baidu(image_path)

        # 2. 百度 OCR（区域识别 — 备选）
        if not baidu_result and plate_region is not None and self.baidu_ready:
            baidu_result = self.recognize_plate_baidu_region(plate_region)

        if baidu_result:
            number = baidu_result["number"]
            color = baidu_result.get("color", "未知")
            self.logger.info("百度 OCR 识别: %s (%s)", number, color)
            return f"{number} (百度OCR)"

        # 3. Tesseract 全牌识别
        tesseract_result = self.recognize_plate_tesseract(plate_region)
        if tesseract_result and self._validate_plate_format(tesseract_result):
            self.logger.info("Tesseract 识别: %s", tesseract_result)
            return f"{tesseract_result} (Tesseract)"

        # 4. 规则识别（逐字符）
        rule_text = ""
        rule_confidence = 0.0
        if char_texts:
            chars = [c for c, _ in char_texts]
            confs = [conf for _, conf in char_texts]
            rule_text = "".join(chars)
            rule_confidence = sum(confs) / len(confs) if confs else 0.0

        if not rule_text:
            return "未检测到字符"
        if rule_confidence < 0.4:
            return f"{rule_text} (置信度低)"
        return f"{rule_text} (规则识别)"

    # =========================================================================
    #  结果绘制
    # =========================================================================

    def draw_results(self) -> np.ndarray:
        result = self.img_rgb.copy()
        for idx, candidate in enumerate(self.candidates):
            x, y, w, h = (
                candidate["x"], candidate["y"],
                candidate["w"], candidate["h"],
            )
            color = (0, 255, 0) if idx == 0 else (255, 0, 0)
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                result,
                f"Candidate {idx + 1}",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )
        return result

    # =========================================================================
    #  调试图像保存
    # =========================================================================

    def save_debug_images(self, output_dir: str = "debug_output") -> None:
        os.makedirs(output_dir, exist_ok=True)
        for name, img in self.debug_images.items():
            cv2.imwrite(os.path.join(output_dir, f"{name}.png"), img)
        self.logger.info("调试图像已保存到 %s", output_dir)

    # =========================================================================
    #  完整流程
    # =========================================================================

    def run(self, image_path: str):
        """执行完整的检测 + 识别流程。

        流程：
          1. 颜色定位（快速筛选）
          2. 多尺度边缘检测 + 形态学 + 轮廓定位
          3. 候选区域评分，选取最优
          4. 字符分割（垂直投影法）
          5. 综合识别（百度 OCR > Tesseract > 规则）

        Returns:
            (result_image, plate_region, character_images, plate_binary, plate_number)
        """
        self.load_image(image_path)
        self.debug_images.clear()

        # ---- 第一步：颜色定位 ----
        color_rect = self.color_based_detect()

        best_result = None
        best_plate = None
        best_chars: list = []
        best_plate_binary = None
        best_plate_number = "未检测到车牌"
        best_score = 0.0

        # ---- 第二步：多尺度检测 ----
        scales = [0.75, 1.0, 1.25, 1.5]
        original_img = self.img_original.copy()
        original_rgb = self.img_rgb.copy()

        for scale in scales:
            try:
                # 缩放图像
                if scale != 1.0:
                    scaled = cv2.resize(
                        original_img, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC,
                    )
                    self.img_original = scaled
                    self.img_rgb = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)

                self.preprocess_image()
                self.edge_detection()
                self.morphological_processing()
                candidates = self.find_license_plate()

                if candidates:
                    plate = self.extract_plate_region()
                    chars: list = []
                    plate_binary = None
                    char_texts: list = []
                    if plate is not None:
                        chars, plate_binary, char_texts = (
                            self.segment_characters()
                        )

                    plate_number = self.recognize_plate(
                        char_texts, plate, image_path=image_path
                    )

                    # 评分：候选数量 + 字符数量 + 颜色匹配
                    score = (
                        len(candidates) * 0.2
                        + (len(chars) if chars else 0) * 0.5
                    )
                    if color_rect and candidates:
                        cx, cy, cw, ch = color_rect
                        bx = candidates[0]["x"]
                        by = candidates[0]["y"]
                        # 颜色定位与轮廓定位的重叠度
                        overlap_x = max(0, min(cx + cw, bx + candidates[0]["w"]) - max(cx, bx))
                        overlap_y = max(0, min(cy + ch, by + candidates[0]["h"]) - max(cy, by))
                        if overlap_x > 0 and overlap_y > 0:
                            score += 1.0

                    if score > best_score:
                        best_score = score
                        best_result = self.draw_results()
                        best_plate = plate
                        best_chars = chars
                        best_plate_binary = plate_binary
                        best_plate_number = plate_number

            except Exception as e:
                self.logger.debug("尺度 %.2f 检测异常: %s", scale, e)
                continue
            finally:
                # 恢复原始图像
                self.img_original = original_img
                self.img_rgb = original_rgb

        # ---- 如果所有尺度都没检测到，使用颜色定位结果 ----
        if best_score == 0 and color_rect:
            self.logger.info("回退到颜色定位结果")
            cx, cy, cw, ch = color_rect
            # 模拟候选
            self.candidates = [
                {
                    "x": cx, "y": cy, "w": cw, "h": ch,
                    "aspect_ratio": cw / max(ch, 1),
                    "area": cw * ch,
                    "score": 0.8,
                    "solidity": 0.8,
                    "texture_score": 0,
                    "contour": np.array([[[cx, cy]], [[cx + cw, cy]],
                                        [[cx + cw, cy + ch]], [[cx, cy + ch]]]),
                }
            ]
            best_plate = self.extract_plate_region()
            if best_plate is not None:
                best_chars, best_plate_binary, char_texts = (
                    self.segment_characters()
                )
                best_plate_number = self.recognize_plate(
                    char_texts, best_plate, image_path=image_path
                )
            best_result = self.draw_results()

        # ---- 最终兜底 ----
        if best_result is None:
            self.preprocess_image()
            self.edge_detection()
            self.morphological_processing()
            self.find_license_plate()
            best_plate = self.extract_plate_region()
            if best_plate is not None:
                best_chars, best_plate_binary, char_texts = (
                    self.segment_characters()
                )
                best_plate_number = self.recognize_plate(
                    char_texts, best_plate, image_path=image_path
                )
            best_result = self.draw_results()

        return (
            best_result, best_plate, best_chars,
            best_plate_binary, best_plate_number,
        )


# ===========================================================================
#  可视化（matplotlib）
# ===========================================================================

def visualize_results(detector: LicensePlateDetector) -> None:
    """使用 matplotlib 可视化检测管线的各阶段结果。"""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(detector.img_rgb)
    axes[0, 0].set_title("原始图像")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(detector.gray, cmap="gray")
    axes[0, 1].set_title("灰度图像")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(detector.binary, cmap="gray")
    axes[0, 2].set_title("二值化图像")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(detector.edges, cmap="gray")
    axes[1, 0].set_title("边缘检测 (Canny)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(detector.morph_result, cmap="gray")
    axes[1, 1].set_title("形态学处理")
    axes[1, 1].axis("off")

    result = detector.draw_results()
    axes[1, 2].imshow(result)
    axes[1, 2].set_title("检测结果")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.show()

    if hasattr(detector, "plate_region") and detector.plate_region is not None:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        ax[0].imshow(detector.plate_region, cmap="gray")
        ax[0].set_title("提取的车牌区域")
        ax[0].axis("off")

        ax[1].imshow(
            detector.debug_images.get("plate_binary", detector.plate_region),
            cmap="gray",
        )
        ax[1].set_title("二值化车牌")
        ax[1].axis("off")
        plt.show()


# ===========================================================================
#  CLI 入口
# ===========================================================================

def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="车牌检测与识别程序")
    parser.add_argument(
        "--image",
        default=os.path.join(script_dir, "license.jpg"),
        help="输入图像路径",
    )
    parser.add_argument("--verbose", action="store_true", help="启用详细日志")
    parser.add_argument(
        "--save-debug", action="store_true", help="保存调试图像"
    )
    parser.add_argument(
        "--baidu-app-id", default="", help="百度 OCR APP_ID"
    )
    parser.add_argument(
        "--baidu-api-key", default="", help="百度 OCR API_KEY"
    )
    parser.add_argument(
        "--baidu-secret-key", default="", help="百度 OCR SECRET_KEY"
    )

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"错误: 图像文件不存在 - {args.image}")
        sys.exit(1)

    detector = LicensePlateDetector(verbose=args.verbose)

    # 初始化百度 OCR（如果提供了密钥）
    if args.baidu_app_id and args.baidu_api_key and args.baidu_secret_key:
        detector.init_baidu_ocr(
            args.baidu_app_id, args.baidu_api_key, args.baidu_secret_key
        )

    try:
        result, plate, chars, plate_binary, plate_number = detector.run(
            args.image
        )

        visualize_results(detector)

        if args.save_debug:
            detector.save_debug_images()

        print(f"\n=== 检测结果 ===")
        print(f"车牌号: {plate_number}")
        print(f"检测到候选区域: {len(detector.candidates)} 个")
        for i, c in enumerate(detector.candidates):
            print(
                f"  候选{i + 1}: x={c['x']}, y={c['y']}, "
                f"w={c['w']}, h={c['h']}"
            )
            print(
                f"            宽高比: {c['aspect_ratio']:.2f}, "
                f"面积: {c['area']}, 矩形度: {c['score']:.2f}"
            )
        print(f"提取到字符: {len(chars)} 个")

    except Exception as e:
        print(f"错误: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
