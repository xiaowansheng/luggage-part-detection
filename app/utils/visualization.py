"""检测可视化：原图与检测框叠加、置信度显示（设计文档第 3 节·结果可视化模块）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

from app.utils.classes import ClassCatalog


@dataclass
class DrawItem:
    class_id: int
    class_name: str
    confidence: float
    bbox: Sequence[float]  # x1, y1, x2, y2，原图像素坐标


def _load_font(size: int) -> ImageFont.ImageFont:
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

    line_w = max(1, round(min(w, h) / 400))
    font_size = max(12, round(min(w, h) / 32))
    font = _load_font(font_size)

    for item in items:
        meta = catalog.by_id(item.class_id)
        color = meta.color if meta else (255, 255, 255)
        x1, y1, x2, y2 = item.bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        label = f"{item.class_name} {item.confidence:.2f}"
        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        tw, th = r - l, b - t
        ty = y1 - th - 2 * line_w
        if ty < 0:
            ty = y2  # 顶部放不下时放到框内底部
        draw.rectangle([x1, ty, x1 + tw + 2 * line_w, ty + th + 2 * line_w], fill=color)
        draw.text((x1 + line_w, ty + line_w), label, fill=(255, 255, 255), font=font)

    return canvas
