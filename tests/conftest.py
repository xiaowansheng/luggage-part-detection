"""测试公共夹具。

默认使用 mock 后端，无需模型权重即可跑全部 API/流水线测试。
"""
from __future__ import annotations

import io
import os
import tempfile

os.environ.setdefault("SUITCASE_BACKEND", "mock")
# 默认关闭难例落盘，避免测试写盘；专门的用例会显式开启并指向临时目录
os.environ.setdefault("SUITCASE_HARD_EXAMPLE_CAPTURE", "false")
# 批量任务状态落盘指向临时目录，避免测试污染仓库 data/
os.environ.setdefault("SUITCASE_BATCH_STATE_DIR", tempfile.mkdtemp(prefix="suitcase_batch_test_"))

import pytest
from PIL import Image, ImageDraw


def make_suitcase_image(w: int = 640, h: int = 480, fmt: str = "JPEG") -> bytes:
    """画一张简笔行李箱图：箱体 + 拉杆 + 两个轮子。"""
    img = Image.new("RGB", (w, h), (240, 240, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([160, 80, 480, 400], fill=(70, 110, 170), outline=(30, 30, 30), width=3)
    d.rectangle([300, 40, 340, 80], fill=(40, 40, 40))  # 拉杆
    d.rectangle([280, 60, 360, 82], fill=(90, 90, 90))  # 提手
    d.ellipse([180, 400, 230, 440], fill=(20, 20, 20))  # 轮子
    d.ellipse([420, 400, 470, 440], fill=(20, 20, 20))  # 轮子
    d.rectangle([470, 180, 505, 240], fill=(250, 220, 90))  # 行李标签
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_batch_images(root, n_good: int = 2, with_bad: bool = True) -> list[str]:
    """在 root 目录写入批量测试图片，返回图片引用（绝对路径）列表。

    with_bad 时额外写入一张内容损坏的 jpg（模拟逐图解码失败 -> PARTIAL_SUCCESS）。
    """
    from pathlib import Path

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    refs: list[str] = []
    for i in range(n_good):
        p = root / f"img{i:03d}.jpg"
        p.write_bytes(make_suitcase_image(320, 240))
        refs.append(str(p))
    if with_bad:
        p = root / "bad.jpg"
        p.write_bytes(b"\xff\xd8\xff\xe0 broken")
        refs.append(str(p))
    return refs


@pytest.fixture
def sample_jpeg() -> bytes:
    """函数级：默认尺寸（640x480）的简笔行李箱 JPEG 字节，作上传接口用例的请求文件。"""
    return make_suitcase_image()


@pytest.fixture
def sample_png() -> bytes:
    """函数级：同一张简笔图的 PNG 编码，验证非 JPEG 格式也能走通接口。"""
    return make_suitcase_image(fmt="PNG")


def build_client(monkeypatch, **env):
    """按环境变量覆盖构建一个 TestClient（Settings 在 create_app 时读取环境变量）。"""
    for k, v in env.items():
        monkeypatch.setenv(f"SUITCASE_{k.upper()}", str(v))
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app()
    return TestClient(app), app


@pytest.fixture
def client():
    """函数级 TestClient：mock 后端默认环境，进入时创建 app、退出时释放资源。"""
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
