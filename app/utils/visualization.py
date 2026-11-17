"""检测可视化：原图与检测框叠加、置信度显示（设计文档第 3 节·结果可视化模块）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

from app.utils.classes import ClassCatalog


@dataclass
class DrawItem:
    """单条待绘制的检测结果（轻量视图对象，与 services 层的 RawDetection 解耦）。"""

    class_id: int  # 权威类别 id（catalog.by_id 查配色，查不到回退白色）
    class_name: str  # 标签文本组成部分：与置信度拼成 "name 0.87"
    confidence: float  # [0,1]，绘制时保留两位小数
    bbox: Sequence[float]  # x1, y1, x2, y2，原图像素坐标


def _load_font(size: int) -> ImageFont.ImageFont:
    """加载指定像素大小的内置字体；旧版 Pillow 不支持 size 时退回默认字号。"""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 不支持 size 参数
        return ImageFont.load_default()


def draw_detections(
    image: Image.Image,
    items: Iterable[DrawItem],
    catalog: ClassCatalog,
) -> Image.Image:
    """在原图副本上绘制检测框、类别名与置信度，返回新图像。"""
    canvas = image.copy()
    if canvas.mode != "RGB":
        canvas = canvas.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size

    # 线宽与字号随短边自适应：小图不至于糊成一团，大图不至于细到看不见
    line_w = max(1, round(min(w, h) / 400))
    font_size = max(12, round(min(w, h) / 32))
    font = _load_font(font_size)

    for item in items:
        meta = catalog.by_id(item.class_id)
        color = meta.color if meta else (255, 255, 255)
        x1, y1, x2, y2 = item.bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        label = f"{item.class_name} {item.confidence:.2f}"
        # 量取文本尺寸画同色底块，保证标签在任意背景上可读
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        tw, th = right - left, bottom - top
        ty = y1 - th - 2 * line_w  # 标签默认贴框上方，间隙 2 倍线宽
        if ty < 0:
            ty = y2  # 顶部放不下时放到框内底部
        draw.rectangle([x1, ty, x1 + tw + 2 * line_w, ty + th + 2 * line_w], fill=color)
        draw.text((x1 + line_w, ty + line_w), label, fill=(255, 255, 255), font=font)

    return canvas
