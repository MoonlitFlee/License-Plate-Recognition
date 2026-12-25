# License Plate Recognition

中国车牌检测与识别系统 —— 基于 OpenCV 经典计算机视觉 + Tesseract OCR 的桌面应用。

## 项目背景

车牌识别是智能交通、停车场管理的核心环节，人工登记效率低、易出错，因此开发自动化识别方案。本项目实现了车牌定位（边缘检测 / 轮廓提取）、字符分割、字符识别全流程，自动输出车牌信息。

## 功能特性

- **车牌定位**：Canny 边缘检测 + 形态学处理 + 轮廓筛选，支持纹理分析增强检测
- **多尺度检测**：在 5 个缩放级别上运行检测管线，自动选取最优结果
- **字符分割**：连通组件分析（Connected Components）自动分割字符，支持固定宽度回退
- **字符识别**：
  - 规则识别：基于像素密度、投影、孔洞检测等启发式特征
  - Tesseract OCR：作为回退/验证，支持中英文字符
  - 位置感知：中文省份、英文字母、分隔符分别处理
- **PyQt5 GUI**：
  - 实时参数调节（Canny 阈值、面积范围、宽高比）
  - 检测结果与中间过程可视化（调试图像面板）
  - 批量处理多张图片
  - 结果保存（原图标注、车牌裁剪、调试中间产物）
- **CLI 命令行**：支持 `--image` / `--verbose` / `--save-debug` 参数，适合脚本集成

## 项目结构

```
License Plate Recognition/
├── app.py                      # PyQt5 GUI 应用入口
├── license_plate_detector.py   # 核心检测与识别模块（GUI 和 CLI 共用）
├── license.jpg                 # 示例测试图像
├── requirements.txt            # Python 依赖
├── .gitignore
└── README.md
```

## 环境要求

- Python 3.8+
- [Tesseract-OCR](https://github.com/UB-Mannheim/tesseract/wiki)（可选，用于 OCR 回退识别）
  - Windows：安装时勾选中文简体语言包（`chi_sim`）
  - macOS：`brew install tesseract tesseract-lang`
  - Linux：`sudo apt install tesseract-ocr tesseract-ocr-chi-sim`

## 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/w1a1n1g1/License-Plate-Recognition.git
cd "License Plate Recognition"

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 GUI 应用
python app.py

# 4. 或使用命令行
python license_plate_detector.py --image license.jpg --verbose --save-debug
```

## GUI 使用说明

1. 点击 **打开图像** 选择一张包含车牌的图片
2. 在左侧面板调节检测参数（默认可直接使用）
3. 点击 **开始检测**
4. 查看检测结果标签页：原始图像、标注框、提取的车牌、分割字符、识别结果
5. 切换到调试图像标签页查看各阶段中间产物
6. 点击 **保存结果** 导出所有图像到指定目录
7. 点击 **批量处理** 可一次处理多张图片

## 检测管线

```
输入图像
  → 灰度化
  → CLAHE 直方图均衡化
  → 高斯滤波
  → 自适应阈值二值化
  → Canny 边缘检测
  → 形态学闭运算 + 开运算
  → 轮廓查找与几何过滤（宽高比 / 面积 / 矩形度 / 凸包实心度）
  → 纹理分析（Sobel 梯度方差）
  → 多尺度投票选取最优候选
  → 车牌区域提取与归一化
  → 连通组件字符分割
  → 规则识别 + Tesseract OCR 融合
  → 输出车牌号
```

## 可调参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| Canny 低阈值 | 50 | 边缘检测低阈值 |
| Canny 高阈值 | 150 | 边缘检测高阈值 |
| 面积最小值 | 3000 | 候选区域最小面积 (px²) |
| 面积最大值 | 80000 | 候选区域最大面积 (px²) |
| 宽高比最小值 | 3.0 | 车牌最小宽高比 |
| 宽高比最大值 | 6.0 | 车牌最大宽高比 |

## 依赖

| 包 | 用途 |
|----|------|
| `opencv-python` | 图像处理全流程 |
| `numpy` | 数组运算、投影与统计 |
| `PyQt5` | GUI 框架 |
| `pytesseract` | Tesseract OCR 接口（可选） |
| `matplotlib` | CLI 模式可视化 |

## 技术栈

Python + OpenCV（图像处理、形态学操作）+ PyQt5（GUI）+ Tesseract OCR（字符识别）

## 局限性

- 规则识别基于手工特征（像素密度、投影等），对不同字体/光照/角度的泛化能力有限
- 目前仅支持中国大陆标准蓝底车牌格式
- 新能源绿牌、黄牌等特殊颜色/格式可能需要调整预处理逻辑
- 建议在光照均匀、拍摄角度端正的场景下使用

## License

本项目采用 [GNU General Public License v3.0](LICENSE)（GPL-3.0）。

> 说明：界面依赖 PyQt5（GPL-3.0），因此整体按 GPL-3.0 发布；如需闭源或商业分发，请替换为 PySide6（LGPL）或购买 PyQt 商业许可。
>
> 示例图片 `license.jpg` 仅用于演示，来源不明；如涉版权可自行替换或删除。`.env.example` 仅含占位符，请勿把真实密钥提交到仓库。
