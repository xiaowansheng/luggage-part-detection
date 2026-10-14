"""图片校验、预处理与坐标还原（设计文档 7.2 输入规格、7.3 推理处理流程）。"""
from __future__ import annotations

import io
import secrets
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from app import errors

# 设计文档 7.2：仅支持 JPEG / PNG，其他格式返回 415
_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sniff_format(data: bytes) -> str | None:
    if data[:3] == _JPEG_MAGIC:
        return "JPEG"
    if data[:8] == _PNG_MAGIC:
        return "PNG"
    return None


def new_request_id() -> str:
    return f"req-{secrets.token_hex(6)}"


def new_image_id() -> str:
    return f"img-{secrets.token_hex(3)}"


@dataclass
class LoadedImage:
    image: Image.Image  # RGB，已按 EXIF 方向旋转、剥离 EXIF
    width: int
    height: int
    resized: bool  # 是否因超出长边上限被压缩
    warnings: list[str]


def validate_and_load(
    data: bytes,
    *,
    max_bytes: int,
    max_long_side: int,
    min_long_side: int = 0,
    downscale_oversize: bool = True,
) -> LoadedImage:
    """校验并解码一张图片字节。

    校验顺序与错误码（设计文档 7.1/7.2）：
    大小超限 -> 413；格式不支持 -> 415；解码失败 -> 422。
    """
    warnings: list[str] = []
    if len(data) > max_bytes:
        raise errors.file_too_large(
            f"图片大小 {len(data) / 1024 / 1024:.2f} MB 超过上限 {max_bytes / 1024 / 1024:.1f} MB"
        )
    if not data:
        raise errors.decode_failed("图片内容为空")
    fmt = sniff_format(data)
    if fmt is None:
        raise errors.unsupported_format("仅支持 JPEG / PNG 图片")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            # 按 EXIF 方向自动旋转
            image = ImageOps.exif_transpose(img)
    except errors.ApiError:
        raise
    except Exception as exc:  # PIL 解码异常统一归为 422
        raise errors.decode_failed(f"图片解码失败: {exc}") from exc

    # 剥离 EXIF 等元数据：统一转成新的 RGB 图像，后续任何输出图均不带原始 EXIF
    image = image.convert("RGB")
    image.info = {}

    width, height = image.size
    resized = False
    long_side = max(width, height)
    if long_side > max_long_side:
        if not downscale_oversize:
            raise errors.file_too_large(
                f"图片长边 {long_side}px 超过上限 {max_long_side}px"
            )
        scale = max_long_side / long_side
        image = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.LANCZOS,
        )
        width, height = image.size
        resized = True
        warnings.append(f"长边超过 {max_long_side}px，已按比例压缩至 {width}x{height}")
    elif min_long_side and long_side < min_long_side:
        # 分辨率下限是建议值（设计文档 7.2），只告警不拒绝
        warnings.append(
            f"图片长边 {long_side}px 低于建议值 {min_long_side}px，小尺寸部件检出不可靠"
        )

    return LoadedImage(
        image=image, width=width, height=height, resized=resized, warnings=warnings
    )


@dataclass
class LetterboxResult:
    image: np.ndarray  # uint8, HWC, RGB，尺寸 (target, target, 3)
    scale: float  # 原图 -> 缩放后（未含填充）
    pad_x: float  # letterbox 左侧填充像素（整数，与实际粘贴位置一致）
    pad_y: float  # letterbox 顶部填充像素（整数，与实际粘贴位置一致）
    new_w: int
    new_h: int
    target: int


def letterbox(image: Image.Image, target: int, fill: int = 114) -> LetterboxResult:
    """等比例缩放 + 居中填充到 target x target（设计文档 7.3）。

    填充偏移取整数并原样存入结果：坐标还原（restore_boxes）使用同一偏移，
    避免粘贴位置与还原公式之间的亚像素偏差（奇数差时左右/上下填充差 1px）。
    """
    w, h = image.size
    scale = min(target / w, target / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = image.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (target, target), (fill, fill, fill))
    pad_x = round((target - new_w) / 2.0)
    pad_y = round((target - new_h) / 2.0)
    canvas.paste(resized, (pad_x, pad_y))

    return LetterboxResult(
        image=np.asarray(canvas, dtype=np.uint8),
        scale=scale,
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        new_w=new_w,
        new_h=new_h,
        target=target,
    )


def restore_boxes(
    boxes_xyxy: np.ndarray,
    lb: LetterboxResult,
    width: int,
    height: int,
) -> np.ndarray:
    """把 letterbox 输入空间下的框还原到原图坐标（设计文档 7.3 步骤 5）。

    先减去填充偏移，再除以缩放系数，最后裁剪到原图范围。
    """
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - lb.pad_x) / lb.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - lb.pad_y) / lb.scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes.astype(np.float32)
