"""图像校验、EXIF、letterbox 与坐标还原的单元测试（设计文档 7.2 / 7.3）。"""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app import errors
from app.utils.image import (
    letterbox,
    restore_boxes,
    sniff_format,
    validate_and_load,
)


def _png_bytes(w: int = 64, h: int = 32, color=(10, 20, 30)) -> bytes:
    """生成最小合法 PNG 字节流（纯色，默认 64x32），作为各校验用例的基线输入。"""
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


class TestSniffFormat:
    """sniff_format 魔数嗅探：只认 JPEG/PNG 文件头，其余一律 None（不信任扩展名）。"""

    def test_jpeg(self):
        """JPEG 魔数（FF D8 FF 前缀）识别为 "JPEG"。"""
        assert sniff_format(b"\xff\xd8\xff\xe0 rest") == "JPEG"

    def test_png(self):
        """PNG 完整 8 字节魔数识别为 "PNG"。"""
        assert sniff_format(b"\x89PNG\r\n\x1a\n rest") == "PNG"

    def test_other(self):
        """GIF 与纯文本均不匹配白名单魔数：返回 None，上层据此抛 415。"""
        assert sniff_format(b"GIF89a.....") is None
        assert sniff_format(b"plain text") is None


class TestValidateAndLoad:
    """validate_and_load 校验矩阵：字节数 413、格式 415、解码失败 422、EXIF 转正、
    长边压缩/拒绝、低分辨率告警与解码前防护（像素总数、长边）。
    """

    def test_ok_png(self):
        """合法 PNG 的对照组：尺寸、RGB 模式正确且无告警；其余用例逐一破坏一个条件。"""
        loaded = validate_and_load(_png_bytes(), max_bytes=10_000, max_long_side=6000)
        assert (loaded.width, loaded.height) == (64, 32)
        assert loaded.image.mode == "RGB"
        assert loaded.warnings == []

    def test_413_oversize(self):
        """字节数超过 max_bytes：解码前即抛 413（file_too_large）。"""
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(_png_bytes(), max_bytes=10, max_long_side=6000)
        assert e.value.status_code == 413

    def test_415_unsupported(self):
        """BMP 能被 PIL 解码，但魔数不在白名单：415 发生在嗅探阶段，不进入解码。"""
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="BMP")
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(buf.getvalue(), max_bytes=10_000, max_long_side=6000)
        assert e.value.status_code == 415

    def test_415_garbage(self):
        """纯垃圾字节无任何已知魔数：415（格式校验先于解码）。"""
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(b"not an image at all", max_bytes=10_000, max_long_side=6000)
        assert e.value.status_code == 415

    def test_422_corrupt_jpeg(self):
        """JPEG 魔数合法但负载损坏：嗅探通过、解码失败 -> 422，与 415 区分「格式对但内容坏」。"""
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(
                b"\xff\xd8\xff\xe0 broken payload", max_bytes=10_000, max_long_side=6000
            )
        assert e.value.status_code == 422

    def test_422_truncated_png(self):
        """合法 PNG 截去一半字节：解码中断 -> 422。"""
        data = _png_bytes()
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(data[: len(data) // 2], max_bytes=10_000, max_long_side=6000)
        assert e.value.status_code == 422

    def test_exif_orientation_transposed(self):
        """带 EXIF 方向标记的 JPEG 解码后自动转正：宽高对调（200x100 -> 100x200），
        后续推理与坐标还原均基于转正后的尺寸。
        """
        # orientation=6（需要旋转 90°）：200x100 -> 100x200
        img = Image.new("RGB", (200, 100), (200, 30, 30))
        exif = Image.Exif()
        exif[274] = 6
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        loaded = validate_and_load(buf.getvalue(), max_bytes=100_000, max_long_side=6000)
        assert (loaded.width, loaded.height) == (100, 200)

    def test_oversize_long_side_downscaled(self):
        """长边 400 超上限 100 且允许压缩：等比缩放至 100x50，resized=True 并附告警。"""
        loaded = validate_and_load(
            _png_bytes(w=400, h=200), max_bytes=1_000_000, max_long_side=100
        )
        assert max(loaded.width, loaded.height) == 100
        assert loaded.resized is True
        # 等比：宽 100 高 50
        assert (loaded.width, loaded.height) == (100, 50)

    def test_oversize_reject_when_no_downscale(self):
        """downscale_oversize=False 时超长边不再压缩而是直接拒绝：413。"""
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(
                _png_bytes(w=400, h=200),
                max_bytes=1_000_000,
                max_long_side=100,
                downscale_oversize=False,
            )
        assert e.value.status_code == 413

    def test_min_resolution_warning_only(self):
        """低于 min_long_side 是建议值语义：不拒绝，仅在 warnings 提示（提示含建议值 1280）。"""
        loaded = validate_and_load(
            _png_bytes(w=64, h=32),
            max_bytes=1_000_000,
            max_long_side=6000,
            min_long_side=1280,
        )
        assert loaded.warnings and "1280" in loaded.warnings[0]

    def test_pixel_cap_rejected_before_decode(self):
        """像素总数超限在解码前拒绝（413），且不受 downscale_oversize 影响。"""
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(
                _png_bytes(w=200, h=100),
                max_bytes=1_000_000,
                max_long_side=6000,
                max_pixels=10_000,
            )
        assert e.value.status_code == 413
        assert "像素总数" in e.value.message

    def test_pixel_cap_default_allows_normal_images(self):
        """不传 max_pixels 时用默认上限，常规图片不受影响。"""
        loaded = validate_and_load(
            _png_bytes(w=200, h=100), max_bytes=1_000_000, max_long_side=6000
        )
        assert (loaded.width, loaded.height) == (200, 100)

    def test_zero_max_long_side_disables_limit(self):
        """max_long_side=0 表示关闭长边限制，不能被缩放成 1x1。"""
        loaded = validate_and_load(
            _png_bytes(w=200, h=100), max_bytes=1_000_000, max_long_side=0
        )
        assert (loaded.width, loaded.height) == (200, 100)
        assert loaded.resized is False

    def test_long_side_reject_before_decode(self):
        """拒绝压缩模式下，超长边在解码前即 413（不再先解码后拒绝）。"""
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(
                _png_bytes(w=4000, h=200),
                max_bytes=10_000_000,
                max_long_side=1000,
                downscale_oversize=False,
            )
        assert e.value.status_code == 413
        assert "长边" in e.value.message


class TestLetterbox:
    """letterbox 几何与 restore_boxes 坐标还原：缩放/填充参数、往返一致性、越界裁剪、
    空输入与极端长宽比兜底。
    """

    def test_geometry(self):
        """640x480 -> 960 letterbox 几何：scale=1.5、new=(960,720)、pad_x=0/pad_y=120、
        画布 (960,960,3)——这些参数正是 restore_boxes 的还原依据。
        """
        lb = letterbox(Image.new("RGB", (640, 480)), 960)
        assert lb.target == 960
        assert lb.image.shape == (960, 960, 3)
        assert lb.scale == pytest.approx(960 / 640)
        assert lb.pad_x == pytest.approx(0.0)
        assert lb.pad_y == pytest.approx(120.0)
        assert (lb.new_w, lb.new_h) == (960, 720)

    def test_restore_roundtrip(self):
        """坐标还原与 letterbox 互逆：原图整框的 letterbox 空间坐标还原后回到原图 (0,0,640,480)。"""
        img = Image.new("RGB", (640, 480))
        lb = letterbox(img, 960)
        # 原图整框 (0,0,640,480) 在 letterbox 空间应为 (0,120,960,840)
        boxes = np.array([[0.0, 120.0, 960.0, 840.0]])
        back = restore_boxes(boxes, lb, 640, 480)
        assert np.allclose(back, [[0, 0, 640, 480]], atol=0.5)

    def test_restore_clips_to_bounds(self):
        """越界框还原后裁剪到原图范围：模型可能输出负坐标/超界框，clip 防止下游绘图与关联出错。"""
        img = Image.new("RGB", (640, 480))
        lb = letterbox(img, 960)
        boxes = np.array([[-40.0, 80.0, 2000.0, 2000.0]])
        back = restore_boxes(boxes, lb, 640, 480)
        assert back[0, 0] >= 0 and back[0, 1] >= 0
        assert back[0, 2] <= 640 and back[0, 3] <= 480

    def test_restore_empty(self):
        """空框数组透传：返回 (0,4) 形状，不做任何几何计算。"""
        lb = letterbox(Image.new("RGB", (64, 64)), 128)
        assert restore_boxes(np.zeros((0, 4)), lb, 64, 64).shape == (0, 4)

    def test_extreme_aspect_ratio_no_crash(self):
        """1×3000 的极端长宽比：非约束边兜底为 1px，不再抛 ValueError -> 500。"""
        lb = letterbox(Image.new("RGB", (1, 3000)), 1280)
        assert lb.image.shape == (1280, 1280, 3)
        assert lb.new_w == 1 and lb.new_h == 1280
