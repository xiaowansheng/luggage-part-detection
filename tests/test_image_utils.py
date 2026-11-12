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
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


class TestSniffFormat:
    def test_jpeg(self):
        assert sniff_format(b"\xff\xd8\xff\xe0 rest") == "JPEG"

    def test_png(self):
        assert sniff_format(b"\x89PNG\r\n\x1a\n rest") == "PNG"

    def test_other(self):
        assert sniff_format(b"GIF89a.....") is None
        assert sniff_format(b"plain text") is None


class TestValidateAndLoad:
    def test_ok_png(self):
        loaded = validate_and_load(_png_bytes(), max_bytes=10_000, max_long_side=6000)
        assert (loaded.width, loaded.height) == (64, 32)
        assert loaded.image.mode == "RGB"
        assert loaded.warnings == []

    def test_413_oversize(self):
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(_png_bytes(), max_bytes=10, max_long_side=6000)
        assert e.value.status_code == 413

    def test_415_unsupported(self):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="BMP")
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(buf.getvalue(), max_bytes=10_000, max_long_side=6000)
        assert e.value.status_code == 415

    def test_415_garbage(self):
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(b"not an image at all", max_bytes=10_000, max_long_side=6000)
        assert e.value.status_code == 415

    def test_422_corrupt_jpeg(self):
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(
                b"\xff\xd8\xff\xe0 broken payload", max_bytes=10_000, max_long_side=6000
            )
        assert e.value.status_code == 422

    def test_422_truncated_png(self):
        data = _png_bytes()
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(data[: len(data) // 2], max_bytes=10_000, max_long_side=6000)
        assert e.value.status_code == 422

    def test_exif_orientation_transposed(self):
        # orientation=6（需要旋转 90°）：200x100 -> 100x200
        img = Image.new("RGB", (200, 100), (200, 30, 30))
        exif = Image.Exif()
        exif[274] = 6
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        loaded = validate_and_load(buf.getvalue(), max_bytes=100_000, max_long_side=6000)
        assert (loaded.width, loaded.height) == (100, 200)

    def test_oversize_long_side_downscaled(self):
        loaded = validate_and_load(
            _png_bytes(w=400, h=200), max_bytes=1_000_000, max_long_side=100
        )
        assert max(loaded.width, loaded.height) == 100
        assert loaded.resized is True
        # 等比：宽 100 高 50
        assert (loaded.width, loaded.height) == (100, 50)

    def test_oversize_reject_when_no_downscale(self):
        with pytest.raises(errors.ApiError) as e:
            validate_and_load(
                _png_bytes(w=400, h=200),
                max_bytes=1_000_000,
                max_long_side=100,
                downscale_oversize=False,
            )
        assert e.value.status_code == 413

    def test_min_resolution_warning_only(self):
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
    def test_geometry(self):
        lb = letterbox(Image.new("RGB", (640, 480)), 960)
        assert lb.target == 960
        assert lb.image.shape == (960, 960, 3)
        assert lb.scale == pytest.approx(960 / 640)
        assert lb.pad_x == pytest.approx(0.0)
        assert lb.pad_y == pytest.approx(120.0)
        assert (lb.new_w, lb.new_h) == (960, 720)

    def test_restore_roundtrip(self):
        img = Image.new("RGB", (640, 480))
        lb = letterbox(img, 960)
        # 原图整框 (0,0,640,480) 在 letterbox 空间应为 (0,120,960,840)
        boxes = np.array([[0.0, 120.0, 960.0, 840.0]])
        back = restore_boxes(boxes, lb, 640, 480)
        assert np.allclose(back, [[0, 0, 640, 480]], atol=0.5)

    def test_restore_clips_to_bounds(self):
        img = Image.new("RGB", (640, 480))
        lb = letterbox(img, 960)
        boxes = np.array([[-40.0, 80.0, 2000.0, 2000.0]])
        back = restore_boxes(boxes, lb, 640, 480)
        assert back[0, 0] >= 0 and back[0, 1] >= 0
        assert back[0, 2] <= 640 and back[0, 3] <= 480

    def test_restore_empty(self):
        lb = letterbox(Image.new("RGB", (64, 64)), 128)
        assert restore_boxes(np.zeros((0, 4)), lb, 64, 64).shape == (0, 4)

    def test_extreme_aspect_ratio_no_crash(self):
        """1×3000 的极端长宽比：非约束边兜底为 1px，不再抛 ValueError -> 500。"""
        lb = letterbox(Image.new("RGB", (1, 3000)), 1280)
        assert lb.image.shape == (1280, 1280, 3)
        assert lb.new_w == 1 and lb.new_h == 1280
