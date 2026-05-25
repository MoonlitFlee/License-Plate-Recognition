"""
车牌检测与识别核心模块

功能：
  - 图像预处理（CLAHE、自适应阈值、高斯滤波）
  - 边缘检测（Canny）与形态学处理
  - 增强版车牌定位（纹理分析、几何约束、多尺度检测）
  - 字符分割（连通组件分析）
  - 字符识别（规则识别 + Tesseract OCR 回退）
  - CLI 命令行接口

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
# 中国省份简称（去重）
# ---------------------------------------------------------------------------
PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"


class LicensePlateDetector:
    """车牌检测与识别器。

    同时支持 GUI（app.py）和 CLI（本文件 __main__）两种使用方式。
    """

    def __init__(self, verbose: bool = False):
        self.params: Dict[str, Any] = {
            "gaussian_kernel": (5, 5),
            "canny_low": 50,
            "canny_high": 150,
            "morph_kernel_close": (11, 5),
            "morph_kernel_open": (3, 3),
            "aspect_ratio_min": 3.0,
            "aspect_ratio_max": 6.0,
            "area_min": 3000,
            "area_max": 80000,
            "plate_width": 140,
            "plate_height": 35,
            "char_width": 20,
            "char_height": 30,
        }
        self.debug_images: Dict[str, np.ndarray] = {}

        # 日志（CLI 使用；GUI 可以忽略）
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

    # ---- 参数更新 ----------------------------------------------------------

    def set_params(self, params: Dict[str, Any]) -> None:
        """从 GUI 滑块热更新检测参数。"""
        self.params.update(params)

    # ---- 图像加载 ----------------------------------------------------------

    def load_image(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        self.img_original = img
        self.img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.logger.info("加载图像: %s 尺寸: %s", image_path, img.shape)
        return img

    # ---- 预处理 ------------------------------------------------------------

    def preprocess_image(self):
        gray = cv2.cvtColor(self.img_original, cv2.COLOR_BGR2GRAY)
        self.debug_images["gray"] = gray

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        self.debug_images["clahe"] = gray

        blurred = cv2.GaussianBlur(gray, self.params["gaussian_kernel"], 0)
        self.debug_images["blurred"] = blurred

        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        self.debug_images["binary"] = binary

        self.gray, self.blurred, self.binary = gray, blurred, binary
        self.logger.info("预处理完成")
        return gray, blurred, binary

    # ---- 边缘检测 ----------------------------------------------------------

    def edge_detection(self) -> np.ndarray:
        edges = cv2.Canny(
            self.blurred, self.params["canny_low"], self.params["canny_high"]
        )
        self.debug_images["edges"] = edges
        self.edges = edges
        self.logger.info("边缘检测完成, 边缘像素: %d", np.count_nonzero(edges))
        return edges

    # ---- 形态学处理 --------------------------------------------------------

    def morphological_processing(self) -> np.ndarray:
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_RECT, self.params["morph_kernel_close"]
        )
        closed = cv2.morphologyEx(self.edges, cv2.MORPH_CLOSE, kernel_close, iterations=1)

        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_RECT, self.params["morph_kernel_open"]
        )
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=1)

        self.debug_images["morphological"] = opened
        self.morph_result = opened
        self.logger.info("形态学处理完成")
        return opened

    # ---- 基础版车牌定位 ----------------------------------------------------

    def find_license_plate(self) -> List[Dict[str, Any]]:
        contours, _ = cv2.findContours(
            self.morph_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: List[Dict[str, Any]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            aspect_ratio = w / h

            if not (self.params["aspect_ratio_min"] < aspect_ratio < self.params["aspect_ratio_max"]):
                continue
            if not (self.params["area_min"] < area < self.params["area_max"]):
                continue

            rect_area = w * h
            rect_score = area / rect_area
            if rect_score < 0.5:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < 0.6:
                continue

            extent = area / rect_area
            if extent < 0.4:
                continue

            if h < 20 or w < 60:
                continue

            img_height = self.img_original.shape[0]
            if y < img_height * 0.1 or y > img_height * 0.9:
                continue

            candidates.append(
                {
                    "x": x, "y": y, "w": w, "h": h,
                    "aspect_ratio": aspect_ratio,
                    "area": area,
                    "score": rect_score,
                    "solidity": solidity,
                    "extent": extent,
                    "contour": cnt,
                }
            )

        candidates.sort(
            key=lambda x: (x["aspect_ratio"] - 4.5) ** 2 + (1 - x["score"])
        )
        self.candidates = candidates[:3]
        self.logger.info("基础检测: %d 个候选", len(self.candidates))
        return self.candidates

    # ---- 增强版车牌定位（纹理分析） ----------------------------------------

    def find_license_plate_enhanced(self) -> List[Dict[str, Any]]:
        contours, _ = cv2.findContours(
            self.morph_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates: List[Dict[str, Any]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            aspect_ratio = w / h

            if not (self.params["aspect_ratio_min"] < aspect_ratio < self.params["aspect_ratio_max"]):
                continue
            if not (self.params["area_min"] < area < self.params["area_max"]):
                continue

            rect_area = w * h
            rect_score = area / rect_area
            if rect_score < 0.5:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            if solidity < 0.6:
                continue

            extent = area / rect_area
            if extent < 0.4:
                continue

            if h < 20 or w < 60:
                continue

            img_height = self.img_original.shape[0]
            if y < img_height * 0.1 or y > img_height * 0.9:
                continue

            # 纹理特征：Sobel 梯度方差
            plate_roi = self.gray[y : y + h, x : x + w]
            if plate_roi.size > 0:
                sx = cv2.Sobel(plate_roi, cv2.CV_64F, 1, 0, ksize=3)
                sy = cv2.Sobel(plate_roi, cv2.CV_64F, 0, 1, ksize=3)
                texture_score = np.var(np.sqrt(sx ** 2 + sy ** 2))
            else:
                texture_score = 0

            if texture_score < 100:
                continue

            candidates.append(
                {
                    "x": x, "y": y, "w": w, "h": h,
                    "aspect_ratio": aspect_ratio,
                    "area": area,
                    "score": rect_score,
                    "solidity": solidity,
                    "extent": extent,
                    "texture_score": texture_score,
                    "contour": cnt,
                }
            )

        candidates.sort(
            key=lambda x: (
                x["texture_score"],
                (x["aspect_ratio"] - 4.5) ** 2,
                1 - x["score"],
                1 - x["solidity"],
            ),
            reverse=True,
        )
        self.candidates = candidates[:5]
        self.logger.info("增强检测: %d 个候选", len(self.candidates))
        return self.candidates

    # ---- 车牌区域提取 ------------------------------------------------------

    def extract_plate_region(self) -> Optional[np.ndarray]:
        if not self.candidates:
            self.logger.warning("没有候选区域")
            return None

        best = self.candidates[0]
        x, y, w, h = best["x"], best["y"], best["w"], best["h"]

        padding = 3
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(self.img_original.shape[1] - x, w + padding * 2)
        h = min(self.img_original.shape[0] - y, h + padding * 2)

        plate = cv2.cvtColor(self.img_original[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        plate = cv2.resize(plate, (self.params["plate_width"], self.params["plate_height"]))

        self.debug_images["plate_region"] = plate
        self.plate_region = plate
        self.logger.info("车牌区域已提取")
        return plate

    # ---- 字符分割 ----------------------------------------------------------

    def segment_characters(self):
        if not hasattr(self, "plate_region") or self.plate_region is None:
            return [], None, []

        plate = self.plate_region
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        plate = cv2.morphologyEx(plate, cv2.MORPH_OPEN, kernel, iterations=1)

        binary = cv2.adaptiveThreshold(
            plate, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        binary = cv2.erode(binary, kernel, iterations=1)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )

        char_candidates = []
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if w > 5 and h > 10 and area > 50:
                char_candidates.append((x, y, w, h, area))

        char_candidates.sort(key=lambda c: c[0])

        # 合并重叠组件
        merged_chars = []
        if char_candidates:
            current = char_candidates[0]
            for c in char_candidates[1:]:
                x, y, w, h, area = c
                px, py, pw, ph, pa = current
                overlap = max(0, min(px + pw, x + w) - max(px, x))
                if overlap > min(pw, w) * 0.5 or x < px + pw - 3:
                    min_x = min(px, x)
                    min_y = min(py, y)
                    max_x = max(px + pw, x + w)
                    max_y = max(py + ph, y + h)
                    current = (min_x, min_y, max_x - min_x, max_y - min_y, pa + area)
                else:
                    merged_chars.append(current)
                    current = c
            if current:
                merged_chars.append(current)

        if len(merged_chars) < 5:
            merged_chars = []
            for start, end in self._fixed_width_segment(binary):
                merged_chars.append((start, 0, end - start, binary.shape[0], 0))

        character_images = []
        char_texts = []
        for idx, item in enumerate(merged_chars[:7]):
            x, y, w, h, area = item
            char_img = binary[y : y + h, x : x + w]
            char_img = self._normalize_char(char_img)
            character_images.append(char_img)
            ch, conf = self._recognize_char(char_img, idx)
            char_texts.append((ch, float(conf)))

        self.debug_images["plate_binary"] = binary
        self.logger.info("分割出 %d 个字符", len(character_images))
        return character_images, binary, char_texts

    def _fixed_width_segment(self, binary: np.ndarray) -> List[Tuple[int, int]]:
        total_w = binary.shape[1]
        char_w = total_w // 7
        rem = total_w % 7
        chars = []
        start = 0
        for i in range(7):
            end = start + char_w + (1 if i < rem else 0)
            if end <= total_w:
                chars.append((start, end))
                start = end
        return chars

    def _normalize_char(self, char_img: np.ndarray) -> np.ndarray:
        if len(char_img.shape) != 2:
            char_img = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)

        char_img = cv2.medianBlur(char_img, 3)
        _, th = cv2.threshold(char_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        white_ratio = np.count_nonzero(th) / th.size
        if white_ratio < 0.5:
            th = 255 - th

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            areas = [cv2.contourArea(c) for c in contours]
            max_idx = int(np.argmax(areas))
            x, y, w, h = cv2.boundingRect(contours[max_idx])
            th = th[y : y + h, x : x + w]

        rows, cols = th.shape
        max_dim = max(rows, cols, 1)
        pad_t = (max_dim - rows) // 2
        pad_b = max_dim - rows - pad_t
        pad_l = (max_dim - cols) // 2
        pad_r = max_dim - cols - pad_l
        th = cv2.copyMakeBorder(th, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)

        th = cv2.resize(
            th, (self.params["char_width"], self.params["char_height"]),
            interpolation=cv2.INTER_AREA,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
        return th

    # ---- 字符识别 ----------------------------------------------------------

    def _recognize_char(self, char_img: np.ndarray, position: int = 0) -> Tuple[str, float]:
        rows, cols = char_img.shape
        char_proc = cv2.copyMakeBorder(char_img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        rows, cols = char_proc.shape

        total = rows * cols
        black = np.count_nonzero(char_proc)
        density = black / total if total > 0 else 0

        if density < 0.03:
            return ("#", 0.0)
        if density > 0.95:
            return ("#", 0.0)

        if position == 0:
            rule_res = self._recognize_chinese(char_proc, density)
        elif position == 1:
            rule_res = self._recognize_letter(char_proc, density)
        elif position == 2:
            rule_res = self._recognize_separator(char_proc)
        else:
            rule_res = self._recognize_alphanumeric(char_proc, density)

        density_clamped = max(0.0, min(1.0, (density - 0.03) / 0.92))
        rule_conf = 0.2 + 0.7 * density_clamped

        ocr_res = None
        ocr_conf = 0.0
        if TESSERACT_AVAILABLE:
            try:
                scale = max(1, 64 // max(rows, cols))
                ocr_img = cv2.resize(
                    char_proc, (cols * scale, rows * scale), interpolation=cv2.INTER_CUBIC
                )
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                ocr_img = clahe.apply(ocr_img)
                _, ocr_img = cv2.threshold(ocr_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                if position == 0:
                    txt = pytesseract.image_to_string(ocr_img, config="--oem 3 --psm 10", lang="chi_sim")
                    ocr_res = txt.strip()
                else:
                    whitelist = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
                    config = f"--oem 3 --psm 10 -c tessedit_char_whitelist={whitelist}"
                    txt = pytesseract.image_to_string(ocr_img, config=config, lang="eng")
                    txt = txt.strip().upper()
                    ocr_res = txt[0] if txt else None

                if ocr_res:
                    ocr_conf = min(0.98, 0.4 + 0.6 * density_clamped)
            except Exception:
                ocr_res = None
                ocr_conf = 0.0

        if ocr_res and len(ocr_res) >= 1:
            return (ocr_res[0], float(ocr_conf))
        return (rule_res, float(rule_conf))

    def _recognize_chinese(self, char_img: np.ndarray, density: float) -> str:
        rows, cols = char_img.shape

        contours, _ = cv2.findContours(char_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return "?"

        x, y, w, h = cv2.boundingRect(contours[0])
        aspect_ratio = w / h

        left_part = char_img[:, : cols // 3]
        mid_part = char_img[:, cols // 3 : 2 * cols // 3]
        right_part = char_img[:, 2 * cols // 3 :]
        ld = np.count_nonzero(left_part) / left_part.size if left_part.size > 0 else 0
        md = np.count_nonzero(mid_part) / mid_part.size if mid_part.size > 0 else 0
        rd = np.count_nonzero(right_part) / right_part.size if right_part.size > 0 else 0

        top_part = char_img[: rows // 3, :]
        bottom_part = char_img[2 * rows // 3 :, :]
        td = np.count_nonzero(top_part) / top_part.size if top_part.size > 0 else 0
        bd = np.count_nonzero(bottom_part) / bottom_part.size if bottom_part.size > 0 else 0

        h_proj = np.sum(char_img, axis=0)
        v_proj = np.sum(char_img, axis=1)
        h_ratio = np.sum(h_proj == 0) / cols
        v_ratio = np.sum(v_proj == 0) / rows

        if 0.4 < density < 0.6:
            if md > ld and md > rd:
                return "沪" if h_ratio > 0.25 else "京"
            elif ld > 0.3 and rd > 0.3:
                return "粤" if bd > td else "浙"

        if 0.35 < density < 0.55:
            if ld > rd * 1.5:
                return "浙"
            elif rd > ld * 1.5:
                return "苏"

        if 0.6 < aspect_ratio < 1.1:
            return "沪" if density > 0.42 else "京"

        if h_ratio > 0.22:
            return "沪"
        if v_ratio > 0.3:
            return "京"
        return "沪"

    def _recognize_letter(self, char_img: np.ndarray, density: float) -> str:
        rows, cols = char_img.shape

        contours, _ = cv2.findContours(char_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        num_contours = len(contours)

        char_inv = 255 - char_img
        contours2, _ = cv2.findContours(char_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = any(cv2.contourArea(c) > 8 for c in contours2)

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

        if has_hole:
            if md > 0.25:
                return "O"
            return "Q" if bd > td * 1.3 else "O"

        if ld > 0.35 and rd < 0.15:
            return "L"

        if num_contours >= 2:
            return "R" if bd > td * 1.2 else "K"

        if md < 0.08:
            return "L" if ld > rd else "P"

        if density > 0.5:
            if bd > td:
                return "Z" if bd > md else "R"
            return "X"
        else:
            if bd > td * 1.1:
                return "R"
            elif td > bd * 1.1:
                return "P"
        return "K"

    def _recognize_separator(self, char_img: np.ndarray) -> str:
        return "·"

    def _recognize_alphanumeric(self, char_img: np.ndarray, density: float) -> str:
        rows, cols = char_img.shape

        contours, _ = cv2.findContours(char_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        num_contours = len(contours)

        char_inv = 255 - char_img
        contours2, _ = cv2.findContours(char_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        has_hole = any(cv2.contourArea(c) > 8 for c in contours2)

        top_half = char_img[: rows // 2, :]
        bottom_half = char_img[rows // 2 :, :]
        td = np.count_nonzero(top_half) / top_half.size
        bd = np.count_nonzero(bottom_half) / bottom_half.size

        left_r = char_img[:, : cols // 3]
        mid_r = char_img[:, cols // 3 : 2 * cols // 3]
        right_r = char_img[:, 2 * cols // 3 :]
        ld = np.count_nonzero(left_r) / left_r.size
        md = np.count_nonzero(mid_r) / mid_r.size
        rd = np.count_nonzero(right_r) / right_r.size

        if has_hole:
            if bd > td * 1.2:
                return "6"
            if td > bd * 1.2:
                return "8"
            return "0"

        if ld > 0.35 and rd < 0.12:
            return "1"

        if num_contours >= 2:
            return "4"

        if md < 0.06:
            return "1" if ld > rd else "7"

        if density > 0.45:
            if bd > td:
                return "2" if bd > md else "3"
            return "5"
        else:
            if bd > td * 1.1:
                return "6"
            elif td > bd * 1.1:
                return "7" if md < 0.08 else "9"
            elif md > 0.3:
                return "8"
        return "8"

    # ---- Tesseract 全牌识别 ------------------------------------------------

    def recognize_plate_tesseract(self, plate_region: Optional[np.ndarray]) -> Optional[str]:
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

            whitelist = f"ABCDEFGHJKLMNPQRSTUVWXYZ0123456789{PROVINCES}"
            custom_config = (
                f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
            )
            text = pytesseract.image_to_string(
                plate_region, config=custom_config, lang="chi_sim+eng"
            )
            text = text.strip().replace(" ", "").replace("\n", "").replace("·", "")

            if self._validate_plate_format(text):
                return text

            for psm in [8, 6]:
                config_alt = f"--oem 3 --psm {psm} -c tessedit_char_whitelist={whitelist}"
                text_alt = pytesseract.image_to_string(
                    plate_region, config=config_alt, lang="chi_sim+eng"
                )
                text_alt = text_alt.strip().replace(" ", "").replace("\n", "").replace("·", "")
                if self._validate_plate_format(text_alt):
                    return text_alt

            return text if len(text) >= 6 else None
        except Exception:
            return None

    def _validate_plate_format(self, text: str) -> bool:
        if not text or len(text) < 7:
            return False
        if text[0] not in PROVINCES:
            return False
        for ch in text[1:]:
            if not (ch.isalnum() or ch in "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"):
                return False
        return True

    # ---- 综合识别 ----------------------------------------------------------

    def recognize_plate(self, char_texts, plate_region=None) -> str:
        tesseract_result = self.recognize_plate_tesseract(plate_region)

        rule_text = ""
        rule_confidence = 0.0
        if char_texts:
            chars = [c for c, _ in char_texts]
            confs = [conf for _, conf in char_texts]
            rule_text = "".join(chars)
            rule_confidence = sum(confs) / len(confs) if confs else 0.0

        if tesseract_result and self._validate_plate_format(tesseract_result):
            if rule_text and len(tesseract_result) == len(rule_text):
                match_score = sum(
                    1 for a, b in zip(tesseract_result, rule_text) if a == b
                ) / len(tesseract_result)
                if match_score > 0.6:
                    return f"{tesseract_result} (高置信度)"
                if rule_confidence > 0.75:
                    return f"{rule_text} (规则识别)"
                return f"{tesseract_result} (OCR识别)"
            return f"{tesseract_result} (OCR识别)"

        if not rule_text:
            return "未检测到字符"
        if rule_confidence < 0.4:
            return f"{rule_text} (置信度低)"
        if rule_confidence < 0.75:
            return f"{rule_text} (中等置信度)"
        return f"{rule_text} (高置信度)"

    # ---- 结果绘制 ----------------------------------------------------------

    def draw_results(self) -> np.ndarray:
        result = self.img_rgb.copy()
        for idx, candidate in enumerate(self.candidates):
            x, y, w, h = candidate["x"], candidate["y"], candidate["w"], candidate["h"]
            color = (0, 255, 0) if idx == 0 else (255, 0, 0)
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                result, f"Candidate {idx+1}", (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )
        return result

    # ---- 调试图像保存 ------------------------------------------------------

    def save_debug_images(self, output_dir: str = "debug_output") -> None:
        os.makedirs(output_dir, exist_ok=True)
        for name, img in self.debug_images.items():
            cv2.imwrite(os.path.join(output_dir, f"{name}.png"), img)
        self.logger.info("调试图像已保存到 %s", output_dir)

    # ---- 完整流程 ----------------------------------------------------------

    def run(self, image_path: str):
        """执行完整的检测+识别流程（含多尺度检测）。

        Returns:
            (result_image, plate_region, character_images, plate_binary, plate_number)
        """
        self.load_image(image_path)

        best_result = None
        best_plate = None
        best_chars = []
        best_plate_binary = None
        best_plate_number = "未检测到车牌"
        best_score = 0

        scales = [0.5, 0.75, 1.0, 1.25, 1.5]

        for scale in scales:
            try:
                if scale != 1.0:
                    scaled_img = cv2.resize(
                        self.img_original, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC,
                    )
                    original_img = self.img_original
                    original_rgb = self.img_rgb
                    self.img_original = scaled_img
                    self.img_rgb = cv2.cvtColor(scaled_img, cv2.COLOR_BGR2RGB)

                self.preprocess_image()
                self.edge_detection()
                self.morphological_processing()
                candidates = self.find_license_plate_enhanced()

                if candidates:
                    plate = self.extract_plate_region()
                    chars = []
                    plate_binary = None
                    char_texts = []
                    if plate is not None:
                        chars, plate_binary, char_texts = self.segment_characters()
                    plate_number = self.recognize_plate(char_texts, plate)
                    score = len(candidates) * 0.3 + (len(chars) if chars else 0) * 0.7

                    if score > best_score:
                        best_score = score
                        best_result = self.draw_results()
                        best_plate = plate
                        best_chars = chars
                        best_plate_binary = plate_binary
                        best_plate_number = plate_number

                if scale != 1.0:
                    self.img_original = original_img
                    self.img_rgb = original_rgb

            except Exception:
                continue

        if best_score == 0:
            self.preprocess_image()
            self.edge_detection()
            self.morphological_processing()
            self.find_license_plate_enhanced()
            best_plate = self.extract_plate_region()
            if best_plate is not None:
                best_chars, best_plate_binary, char_texts = self.segment_characters()
                best_plate_number = self.recognize_plate(char_texts, best_plate)
            best_result = self.draw_results()

        return best_result, best_plate, best_chars, best_plate_binary, best_plate_number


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
        "--image", default=os.path.join(script_dir, "license.png"), help="输入图像路径"
    )
    parser.add_argument("--verbose", action="store_true", help="启用详细日志")
    parser.add_argument("--save-debug", action="store_true", help="保存调试图像")

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"错误: 图像文件不存在 - {args.image}")
        sys.exit(1)

    detector = LicensePlateDetector(verbose=args.verbose)

    try:
        result, plate, chars, plate_binary, plate_number = detector.run(args.image)

        visualize_results(detector)

        if args.save_debug:
            detector.save_debug_images()

        print(f"\n=== 检测结果 ===")
        print(f"车牌号: {plate_number}")
        print(f"检测到候选区域: {len(detector.candidates)} 个")
        for i, c in enumerate(detector.candidates):
            print(
                f"  候选{i+1}: x={c['x']}, y={c['y']}, w={c['w']}, h={c['h']}"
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
