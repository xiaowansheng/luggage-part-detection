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

# 解码前像素总数上限（内存防护）：纯色 PNG 能用极小体积声明巨大尺寸，
# 若长边校验发生在解码后，先解码上亿像素再压缩已是数百 MB 内存尖峰；
# 8,950 万~1.79 亿像素给 PIL 的默认行为是仅告警不拦截，这里显式拒绝。
# 可用 SUITCASE_MAX_IMAGE_PIXELS 覆盖（对应 Settings.max_image_pixels）
DEFAULT_MAX_IMAGE_PIXELS = 80_000_000


def sniff_format(data: bytes) -> str | None:
    """按文件头魔数识别格式（不信任扩展名）；仅认 JPEG / PNG，其余返回 None。"""
    if data[:3] == _JPEG_MAGIC:
        return "JPEG"
    if data[:8] == _PNG_MAGIC:
        return "PNG"
    return None


def new_request_id() -> str:
    """生成请求级唯一 ID（req-<12 位 hex>），用于日志串联与响应回显。"""
    return f"req-{secrets.token_hex(6)}"


def new_image_id() -> str:
    """生成图片级唯一 ID（img-<6 位 hex>），随检测结果返回便于追踪。"""
    return f"img-{secrets.token_hex(3)}"


@dataclass
class LoadedImage:
    """校验解码后的图片及其派生信息，作为推理流水线的图像载体。"""

    image: Image.Image  # RGB，已按 EXIF 方向旋转、剥离 EXIF
    width: int  # 处理后（可能已压缩）图宽，px
    height: int  # 处理后（可能已压缩）图高，px
    resized: bool  # 是否因超出长边上限被压缩
    warnings: list[str]  # 非致命提示（低分辨率等），随 API 响应回传


def validate_and_load(
    data: bytes,
    *,
    max_bytes: int,
    max_long_side: int,
    min_long_side: int = 0,
    downscale_oversize: bool = True,
    max_pixels: int | None = None,
) -> LoadedImage:
    """校验并解码一张图片字节。

    校验顺序与错误码（设计文档 7.1/7.2）：
    大小超限 -> 413；格式不支持 -> 415；解码失败 -> 422；
    长边超限且拒绝压缩 -> 413（解码前拦截）；像素总数超限 -> 413（解码前拦截）。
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
            # 解码前防护：尺寸来自文件头（无需解码），先拦住超长边与像素炸弹
            header_w, header_h = img.size
            if max_long_side and max(header_w, header_h) > max_long_side and not downscale_oversize:
                raise errors.file_too_large(
                    f"图片长边 {max(header_w, header_h)}px 超过上限 {max_long_side}px"
                )
            cap = max_pixels if max_pixels else DEFAULT_MAX_IMAGE_PIXELS
            if header_w * header_h > cap:
                raise errors.file_too_large(
                    f"图片像素总数 {header_w}x{header_h} = "
                    f"{header_w * header_h / 1e6:.0f} MP 超过上限 {cap / 1e6:.0f} MP，"
                    "为防解码内存风险已拒绝（可用 SUITCASE_MAX_IMAGE_PIXELS 调整）"
                )
            img.load()  # 显式解码像素；超尺寸风险已在上面按文件头拦截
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
    # max_long_side=0 表示关闭长边限制（与上面的解码前检查保持一致）；
    # 否则这里会按 scale=0 把图片缩成 1x1
    if max_long_side and long_side > max_long_side:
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
    """letterbox 结果：模型输入张量 + 坐标还原（restore_boxes）所需几何参数。"""

    image: np.ndarray  # uint8, HWC, RGB，尺寸 (target, target, 3)
    scale: float  # 原图 -> 缩放后（未含填充）
    pad_x: float  # letterbox 左侧填充像素（整数，与实际粘贴位置一致）
    pad_y: float  # letterbox 顶部填充像素（整数，与实际粘贴位置一致）
    new_w: int  # 缩放后未填充的图宽，px
    new_h: int  # 缩放后未填充的图高，px
    target: int  # letterbox 目标边长（正方形输入），px


def letterbox(image: Image.Image, target: int, fill: int = 114) -> LetterboxResult:
    """等比例缩放 + 居中填充到 target x target（设计文档 7.3）。

    填充偏移取整数并原样存入结果：坐标还原（restore_boxes）使用同一偏移，
    避免粘贴位置与还原公式之间的亚像素偏差（奇数差时左右/上下填充差 1px）。
    """
    w, h = image.size
    scale = min(target / w, target / h)
    # 极端长宽比（如 1×3000）时非约束边会缩到 0：resize((0, x)) 抛未捕获
    # ValueError -> 500；兜底为 1px（restore 按理论 scale 还原，误差 ≤1px）
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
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
