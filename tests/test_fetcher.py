"""批量图片引用拉取测试（设计文档 V1.3 7.1/7.2：Worker 异步拉取）。"""
from __future__ import annotations

import pytest

from app.config import Settings
from app.errors import ApiError
from app.services.fetcher import fetch_image
from tests.conftest import make_suitcase_image


@pytest.fixture()
def share_dir(tmp_path):
    d = tmp_path / "share"
    d.mkdir()
    (d / "a.jpg").write_bytes(make_suitcase_image(64, 48))
    (d / "bad.jpg").write_bytes(b"\xff\xd8\xff\xe0 broken")
    return d


def _settings(tmp_path, **kw) -> Settings:
    defaults = dict(
        backend="mock",
        batch_local_dir=str(tmp_path / "share"),
        batch_fetch_timeout_seconds=2.0,
    )
    defaults.update(kw)
    return Settings(**defaults)


class TestLocalFetch:
    def test_absolute_path_inside_allowlist(self, tmp_path, share_dir):
        filename, data = fetch_image(str(share_dir / "a.jpg"), _settings(tmp_path))
        assert filename == "a.jpg"
        assert data[:3] == b"\xff\xd8\xff"

    def test_relative_path_resolved_inside_allowlist(self, tmp_path, share_dir):
        filename, data = fetch_image("a.jpg", _settings(tmp_path))
        assert filename == "a.jpg" and data

    def test_file_url(self, tmp_path, share_dir):
        path = share_dir / "a.jpg"
        filename, data = fetch_image(f"file://{path}", _settings(tmp_path))
        assert filename == "a.jpg" and data

    def test_path_outside_allowlist_rejected(self, tmp_path, share_dir):
        outside = tmp_path / "secret.txt"
        outside.write_bytes(b"private")
        with pytest.raises(ApiError) as ei:
            fetch_image(str(outside), _settings(tmp_path))
        assert ei.value.code == 400
        assert "不在允许目录" in ei.value.message

    def test_missing_file_rejected(self, tmp_path, share_dir):
        with pytest.raises(ApiError) as ei:
            fetch_image(str(share_dir / "nope.jpg"), _settings(tmp_path))
        assert ei.value.code == 400

    def test_no_allowlist_configured_rejects_all_local(self, tmp_path, share_dir):
        settings = _settings(tmp_path, batch_local_dir="")
        with pytest.raises(ApiError) as ei:
            fetch_image(str(share_dir / "a.jpg"), settings)
        assert ei.value.code == 400
        assert "白名单" in ei.value.message

    def test_empty_ref_rejected(self, tmp_path):
        with pytest.raises(ApiError) as ei:
            fetch_image("   ", _settings(tmp_path))
        assert ei.value.code == 400

    def test_oversize_rejected(self, tmp_path, share_dir):
        big = share_dir / "big.jpg"
        big.write_bytes(make_suitcase_image(640, 480))  # ~15 KB
        settings = _settings(tmp_path, max_upload_mb=0.001)  # ~1 KB
        with pytest.raises(ApiError) as ei:
            fetch_image(str(big), settings)
        assert ei.value.code == 413

    def test_traversal_escape_rejected(self, tmp_path, share_dir):
        """../ 逃逸白名单目录 -> 400（resolve 后不在白名单内）。"""
        with pytest.raises(ApiError) as ei:
            fetch_image("../secret.txt", _settings(tmp_path))
        assert ei.value.code == 400


class TestHttpFetch:
    def test_unreachable_url_rejected_fast(self, tmp_path):
        """连接不可达的 http 引用 -> 400（下载失败）。"""
        settings = _settings(tmp_path)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://127.0.0.1:1/timeout.jpg", settings)
        assert ei.value.code == 400
        assert "下载失败" in ei.value.message
