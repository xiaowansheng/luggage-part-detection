"""批量图片引用拉取测试（设计文档 V1.3 7.1/7.2：Worker 异步拉取）。"""
from __future__ import annotations

import pytest

from app.config import Settings
from app.errors import ApiError
from app.services.fetcher import fetch_image
from tests.conftest import make_suitcase_image


@pytest.fixture()
def share_dir(tmp_path):
    """白名单共享目录：一张有效 JPEG 与一张内容损坏的 jpg，供本地拉取用例复用。"""
    d = tmp_path / "share"
    d.mkdir()
    (d / "a.jpg").write_bytes(make_suitcase_image(64, 48))
    (d / "bad.jpg").write_bytes(b"\xff\xd8\xff\xe0 broken")
    return d


def _settings(tmp_path, **kw) -> Settings:
    """构造指向白名单共享目录的 Settings；kw 覆盖默认项（mock 后端、2s 拉取超时）。"""
    defaults = dict(
        backend="mock",
        batch_local_dir=str(tmp_path / "share"),
        batch_fetch_timeout_seconds=2.0,
    )
    defaults.update(kw)
    return Settings(**defaults)


class TestLocalFetch:
    """本地路径 / file:// 引用拉取：白名单内放行，越界、逃逸、缺失、超限与未配置白名单一律拒绝。"""

    def test_absolute_path_inside_allowlist(self, tmp_path, share_dir):
        """白名单内绝对路径正常拉取：返回文件名，内容以 JPEG 魔数开头。"""
        filename, data = fetch_image(str(share_dir / "a.jpg"), _settings(tmp_path))
        assert filename == "a.jpg"
        assert data[:3] == b"\xff\xd8\xff"

    def test_relative_path_resolved_inside_allowlist(self, tmp_path, share_dir):
        """相对路径被限制在白名单根目录内解析，能读到同一张图。"""
        filename, data = fetch_image("a.jpg", _settings(tmp_path))
        assert filename == "a.jpg" and data

    def test_file_url(self, tmp_path, share_dir):
        """file:// URL 剥前缀后与本地路径同权（含 Windows 盘符规整），返回文件名与内容。"""
        path = share_dir / "a.jpg"
        filename, data = fetch_image(f"file://{path}", _settings(tmp_path))
        assert filename == "a.jpg" and data

    def test_path_outside_allowlist_rejected(self, tmp_path, share_dir):
        """白名单外真实存在的文件也拒绝（400 + 「不在允许目录」）：防任意文件读取。"""
        outside = tmp_path / "secret.txt"
        outside.write_bytes(b"private")
        with pytest.raises(ApiError) as ei:
            fetch_image(str(outside), _settings(tmp_path))
        assert ei.value.code == 400
        assert "不在允许目录" in ei.value.message

    def test_missing_file_rejected(self, tmp_path, share_dir):
        """路径在白名单内但文件不存在 -> 400。"""
        with pytest.raises(ApiError) as ei:
            fetch_image(str(share_dir / "nope.jpg"), _settings(tmp_path))
        assert ei.value.code == 400

    def test_no_allowlist_configured_rejects_all_local(self, tmp_path, share_dir):
        """未配置白名单（空串）时本地引用一律拒绝（400 + 「白名单」），不静默放行。"""
        settings = _settings(tmp_path, batch_local_dir="")
        with pytest.raises(ApiError) as ei:
            fetch_image(str(share_dir / "a.jpg"), settings)
        assert ei.value.code == 400
        assert "白名单" in ei.value.message

    def test_empty_ref_rejected(self, tmp_path):
        """纯空白引用 -> 400，不进入本地/http 任一分支。"""
        with pytest.raises(ApiError) as ei:
            fetch_image("   ", _settings(tmp_path))
        assert ei.value.code == 400

    def test_oversize_rejected(self, tmp_path, share_dir):
        """上限压到 ~1KB、图片约 15KB -> 413：有界读取超限即拒，不整读再判大小。"""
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
    """http 引用下载主路径：默认放行环回/私网（本机对象存储用法），不可达时报 400「下载失败」。"""

    def test_unreachable_url_rejected_fast(self, tmp_path):
        """连接不可达的 http 引用 -> 400（下载失败）。

        环回地址默认放行（本机 minio 等用法），到达下载阶段后连接拒绝。
        """
        settings = _settings(tmp_path)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://127.0.0.1:1/timeout.jpg", settings)
        assert ei.value.code == 400
        assert "下载失败" in ei.value.message

    def test_ipv6_loopback_default_allowed(self, tmp_path):
        """IPv6 环回 ::1 默认放行：走到下载阶段连接拒绝，报「下载失败」而非「不允许」。"""
        settings = _settings(tmp_path, batch_fetch_timeout_seconds=0.5)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://[::1]:1/x.jpg", settings)
        assert "下载失败" in ei.value.message


class TestSsrfGuard:
    """SSRF 防护：地址策略在连接之前拒绝。"""

    def test_link_local_metadata_always_blocked(self, tmp_path):
        """云元数据端点（169.254.169.254）无论开关一律拒绝。"""
        with pytest.raises(ApiError) as ei:
            fetch_image("http://169.254.169.254/latest/meta-data/", _settings(tmp_path))
        assert ei.value.code == 400
        assert "不允许" in ei.value.message

    def test_loopback_blocked_when_strict(self, tmp_path):
        """收紧模式（allow_private=false）下环回 127.0.0.1 在连接前被地址策略拒绝。"""
        settings = _settings(tmp_path, batch_url_allow_private_ip=False)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://127.0.0.1:9/x.jpg", settings)
        assert "不允许" in ei.value.message

    def test_private_blocked_when_strict(self, tmp_path):
        """收紧模式下私网 10.0.0.1 在连接前被拒绝：默认放行的内网地址可一键收紧。"""
        settings = _settings(tmp_path, batch_url_allow_private_ip=False)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://10.0.0.1/x.jpg", settings)
        assert "不允许" in ei.value.message

    def test_ipv4_mapped_loopback_not_bypass(self, tmp_path):
        """IPv4-mapped IPv6（::ffff:127.0.0.1）按内嵌 IPv4 判定，不能绕过环回策略。"""
        settings = _settings(tmp_path, batch_url_allow_private_ip=False)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://[::ffff:127.0.0.1]:9/x.jpg", settings)
        assert "不允许" in ei.value.message

    def test_private_allowed_by_default(self, tmp_path):
        """私网默认放行（内网对象存储是文档化用法）：不可达报「下载失败」。"""
        settings = _settings(tmp_path, batch_fetch_timeout_seconds=0.3)
        with pytest.raises(ApiError) as ei:
            fetch_image("http://10.255.255.1/x.jpg", settings)
        assert "下载失败" in ei.value.message

    def test_unresolvable_host_rejected(self, tmp_path):
        """主机名无法解析 -> 400（引用无效）。"""
        with pytest.raises(ApiError) as ei:
            fetch_image("http://no-such-host-xyz.invalid/x.jpg", _settings(tmp_path))
        assert ei.value.code == 400

    def test_non_http_redirect_target_scheme_rejected(self, tmp_path):
        """重定向只允许 http(s)：file:// / ftp:// 等协议跳过地址策略或读本机文件。"""
        from app.services.fetcher import _assert_ref_host_allowed

        for url in ("file:///C:/Windows/win.ini", "ftp://example.com/x.jpg"):
            with pytest.raises(ApiError) as ei:
                _assert_ref_host_allowed(url, _settings(tmp_path))
            assert ei.value.code == 400
            assert "http" in ei.value.message

    def test_redirect_to_link_local_blocked(self, tmp_path):
        """重定向每一跳都过地址策略：302 跳云元数据地址 -> 400。"""
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                """任何 GET 都 302 跳向云元数据地址，模拟恶意重定向。"""
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with pytest.raises(ApiError) as ei:
                fetch_image(
                    f"http://127.0.0.1:{port}/redirect.jpg", _settings(tmp_path)
                )
            assert "不允许" in ei.value.message
        finally:
            server.shutdown()
            server.server_close()
