"""API 集成测试：单图（文件流/Base64/路径）/ 批量（URL 列表）/ health / model info / 错误码
（设计文档 7.1、7.2，V1.3 传输方式与状态机）。"""
from __future__ import annotations

import asyncio
import base64
import json
import time

import pytest
from fastapi import Request

from app.api.detect import _read_image_body
from app.config import Settings
from app.errors import ApiError
from tests.conftest import build_client, make_batch_images


def _upload_tuple(name: str, data: bytes):
    """单图接口的 multipart 字段名是 file。"""
    return ("file", (name, data, "image/jpeg"))


def _bare_request(headers: dict[str, str], body: bytes = b"") -> Request:
    """构造最小 Request（头部 + 可选 body）：用于直接验证 _read_image_body 的
    传输层拒绝/放行路径，不经完整 ASGI 应用（receive 必须走构造参数传入）。"""

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/detect",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }
    return Request(scope, receive=receive)


def _wait_done(client, job_id: str, timeout: float = 15.0) -> dict:
    """轮询到任务终态（SUCCESS / PARTIAL_SUCCESS / FAILED）。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/v1/detect/batch/{job_id}")
        assert r.status_code == 200
        data = r.json()["data"]
        if data["status"] in ("SUCCESS", "PARTIAL_SUCCESS", "FAILED"):
            return data
        time.sleep(0.1)
    raise AssertionError("批量任务超时未完成")


class TestBasicEndpoints:
    """基础端点冒烟：health、模型元信息与 Swagger 文档三个入口都可达。"""
    def test_health(self, client):
        """健康检查冒烟：200、code=0、status=ok，backend=mock（测试环境由 conftest 默认设为 mock，不依赖真实权重）。"""
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert body["code"] == 0 and body["data"]["status"] == "ok"
        assert body["data"]["backend"] == "mock"

    def test_model_info(self, client):
        """模型元信息：类别表 15 类（原 7 类含并入标签的 backpack + 新增 8 类）的成员与顺序、
        first_batch 覆盖全集、两阶段职责分层（V1.3 4.4，标签类均为一阶段大目标）。"""
        r = client.get("/api/v1/model/info")
        assert r.status_code == 200
        info = r.json()["data"]
        assert info["class_count"] == 15
        names = [c["name"] for c in info["classes"]]
        assert names[0] == "suitcase_body" and "suitcase_wheel" in names
        # V1.7 类别体系：V1.6 的 7 类（id 6 backpack 直接并入标签）+ 表尾追加的 8 类整箱/包裹标签
        assert names == [
            "suitcase_body", "telescopic_handle", "fixed_handle", "suitcase_wheel", "luggage_tag",
            "luggage_tray", "backpack",
            "suitcase", "duffel_tote", "cardboard_box", "wrapped_luggage",
            "sack_plastic", "tube_cylinder", "oversized_special", "other_unknown",
        ]
        assert "zipper_pull" not in names and "strap" not in names
        first_batch = [c for c in info["classes"] if c["first_batch"]]
        # 标注 / 训练 / 考核范围 = 类别集合本身（15 类）
        assert {c["name"] for c in first_batch} == set(names)
        # 两阶段职责分层（V1.3 4.4）：大目标 13 类走一阶段，小目标 2 类走二阶段
        stages = {c["name"]: c["stage"] for c in info["classes"]}
        assert stages["suitcase_body"] == 1 and stages["fixed_handle"] == 1
        assert stages["luggage_tray"] == 1 and stages["backpack"] == 1
        assert stages["suitcase_wheel"] == 2 and stages["luggage_tag"] == 2
        for label_name in names[7:]:
            assert stages[label_name] == 1

    def test_openapi_docs_available(self, client):
        """Swagger 文档页可达：detect 接口的 requestBody 走 openapi_extra 描述，文档仍应正常渲染。"""
        assert client.get("/docs").status_code == 200


class TestDetectSingle:
    """单图 multipart 上传：正常识别与响应结构、request_id 透传、可视化，及 415/422/413/缺字段错误码与关联开关。"""
    def test_success(self, client, sample_jpeg):
        """mock 后端识别 640x480 简笔画：code=0，宽高/耗时/模型版本/request_id 与响应头齐全；
        检出框 bbox 全部在图内、confidence 落在 (0,1]——覆盖「读取→推理→输出校验」完整链路。
        """
        r = client.post("/api/v1/detect", files=[_upload_tuple("a.jpg", sample_jpeg)])
        assert r.status_code == 200
        body = r.json()
        assert body["code"] == 0 and body["message"] == "success"
        data = body["data"]
        assert data["image_width"] == 640 and data["image_height"] == 480
        assert data["model_version"]
        assert data["inference_time_ms"] > 0
        assert data["total_time_ms"] >= data["inference_time_ms"]
        assert data["request_id"].startswith("req-")
        assert "X-Request-ID" in r.headers
        assert len(data["detections"]) >= 3
        for det in data["detections"]:
            assert len(det["bbox"]) == 4
            x1, y1, x2, y2 = det["bbox"]
            assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
            assert 0 < det["confidence"] <= 1

    def test_request_id_passthrough(self, client, sample_jpeg):
        """客户端自带 X-Request-ID 时原样透传：响应体 data.request_id 与响应头回显同一值（审计关联）。"""
        r = client.post(
            "/api/v1/detect",
            files=[_upload_tuple("a.jpg", sample_jpeg)],
            headers={"X-Request-ID": "req-my-trace-001"},
        )
        assert r.status_code == 200
        assert r.json()["data"]["request_id"] == "req-my-trace-001"
        assert r.headers["X-Request-ID"] == "req-my-trace-001"

    def test_visualize(self, client, sample_jpeg):
        """visualize=true 时返回 visualization_base64，解码后以 PNG 魔数开头（服务端渲染的标注图）。"""
        r = client.post(
            "/api/v1/detect",
            files=[_upload_tuple("a.jpg", sample_jpeg)],
            params={"visualize": "true"},
        )
        assert r.status_code == 200
        vis = r.json()["data"]["visualization_base64"]
        assert vis and base64.b64decode(vis)[:8] == b"\x89PNG\r\n\x1a\n"

    def test_png_also_accepted(self, client, sample_png):
        """PNG 同样被接受：415 只拦 JPEG/PNG 之外的后缀/内容，不能只认 JPEG。"""
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("a.png", sample_png, "image/png"))],
        )
        assert r.status_code == 200

    def test_415_unsupported_format(self, client):
        """text/plain 内容上传 -> 415：外层错误结构 code/message/data 符合统一错误约定（app/errors.py）。"""
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("note.txt", b"hello world", "text/plain"))],
        )
        assert r.status_code == 415
        body = r.json()
        assert body["code"] == 415 and body["data"] is None and body["message"]

    def test_422_corrupt_jpeg(self, client):
        """JPEG 魔数开头但内容损坏 -> 422：内容解码失败独立成码，与 415 格式不支持区分。"""
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("bad.jpg", b"\xff\xd8\xff\xe0 broken", "image/jpeg"))],
        )
        assert r.status_code == 422
        assert r.json()["code"] == 422

    def test_413_file_too_large(self, monkeypatch, sample_jpeg):
        """上限压到 ~1 KB 后上传正常图 -> 413；build_client 按环境变量覆盖上限，隔离本地 .env 的真实配置。"""
        c, _ = build_client(monkeypatch, max_upload_mb=0.001)
        with c:
            r = c.post("/api/v1/detect", files=[_upload_tuple("big.jpg", sample_jpeg)])
        assert r.status_code == 413
        assert r.json()["code"] == 413

    def test_400_empty_body(self, client):
        """空 POST（无 file / image_base64）-> 422：缺字段的请求校验先于业务处理；400 留给「字段在但内容为空」。"""
        r = client.post("/api/v1/detect")
        assert r.status_code == 422  # 缺少必需的 file / image_base64 字段（请求校验）
        assert r.json()["code"] == 422

    def test_association_toggle(self, monkeypatch, sample_jpeg):
        """associate 开关对照：关闭时部件 suitcase_id 全 0（第一版占位语义）；开启后 mock 箱体置信度 > 0.5，
        拉杆/提手/轮子关联到 1 号箱体（设计文档 V1.2 4.5）——两种取值各建独立客户端，互不残留。"""
        # 关闭：suitcase_id 全部为 0（第一版占位语义）；显式设 false，隔离本地 .env
        c1, _ = build_client(monkeypatch, associate="false")
        with c1:
            r = c1.post("/api/v1/detect", files=[_upload_tuple("a.jpg", sample_jpeg)])
            dets = r.json()["data"]["detections"]
            assert dets and all(d["suitcase_id"] == 0 for d in dets)

        # 开启后：mock 的箱体置信度 > 0.5，部件应关联到 1 号箱体（设计文档 V1.2 4.5）
        c2, _ = build_client(monkeypatch, associate="true")
        with c2:
            r = c2.post("/api/v1/detect", files=[_upload_tuple("a.jpg", sample_jpeg)])
            dets = r.json()["data"]["detections"]
            by_name = {d["class_name"]: d for d in dets}
            assert by_name["suitcase_body"]["suitcase_id"] == 1
            assert by_name["suitcase_wheel"]["suitcase_id"] == 1
            assert by_name["telescopic_handle"]["suitcase_id"] == 1


class TestDetectBase64:
    """V1.3 7.1：单图接口支持二进制文件流或 Base64 上传。"""

    def test_base64_upload(self, client, sample_jpeg):
        """JSON Base64 上传与 multipart 等效：尺寸/检出/耗时正常（V1.3 7.1 的第二种传输方式）。"""
        r = client.post(
            "/api/v1/detect",
            json={"image_base64": base64.b64encode(sample_jpeg).decode("ascii"),
                  "filename": "a.jpg"},
        )
        assert r.status_code == 200
        data = r.json()["data"]
        assert data["image_width"] == 640 and data["detections"]
        assert data["inference_time_ms"] > 0

    def test_base64_invalid(self, client):
        """image_base64 不是合法 base64 -> 422：编码层失败单独成码，不会以 500 形式漏出。"""
        r = client.post("/api/v1/detect", json={"image_base64": "!!not-base64!!"})
        assert r.status_code == 422
        assert r.json()["code"] == 422

    def test_base64_of_corrupt_image(self, client):
        """base64 合法但解码出坏图 -> 422：与编码非法区分——出错位置不同（图片解码层 vs base64 解码层）。"""
        payload = base64.b64encode(b"\xff\xd8\xff\xe0 broken").decode("ascii")
        r = client.post("/api/v1/detect", json={"image_base64": payload})
        assert r.status_code == 422  # base64 合法但图片解码失败
        assert r.json()["code"] == 422

    def test_base64_oversize(self, monkeypatch, sample_jpeg):
        """解码后图片超限 -> 413：JSON 路径按 base64 膨胀 4/3 计阈值，与 multipart 大小限制分开验证。"""
        c, _ = build_client(monkeypatch, max_upload_mb=0.001)
        with c:
            payload = base64.b64encode(sample_jpeg).decode("ascii")
            r = c.post("/api/v1/detect", json={"image_base64": payload})
        assert r.status_code == 413

    def test_base64_empty_decoded(self, client):
        """空串 base64 -> 400：编码合法但解码结果为空，属调用方需修正的业务错误（区别于 422 解码失败）。"""
        r = client.post("/api/v1/detect", json={"image_base64": ""})
        assert r.status_code == 400  # base64 合法但解码后为空
        assert r.json()["code"] == 400


class TestContentLengthGuard:
    """单图接口的 Content-Length 预检：超大请求体在读入内存/临时盘之前拒绝。"""

    def test_over_limit_raises_413(self):
        """Content-Length 超限直接抛 413 ApiError、message 原样透传——超大请求在读入内存/临时盘之前拒绝。"""
        from app.api.detect import _content_length_guard
        from app.errors import ApiError

        with pytest.raises(ApiError) as e:
            _content_length_guard("999999999", 1000, "请求体超限")
        assert e.value.status_code == 413
        assert e.value.message == "请求体超限"

    def test_none_invalid_or_small_pass(self):
        """三类放行情形：无 Content-Length（chunked）、非法值、正常值——预检只拒确定超限的请求，避免误伤。"""
        from app.api.detect import _content_length_guard

        # 无 Content-Length（chunked）或非法值：交给读完后的精确校验兜底
        _content_length_guard(None, 1000, "x")
        _content_length_guard("abc", 1000, "x")
        _content_length_guard("100", 1000, "x")

    def test_chunked_body_read_is_bounded(self):
        """无 Content-Length 时也按 limit 截断读取，不会整段读进内存。"""
        import asyncio

        from app.api.detect import _read_body_limited

        class FakeRequest:
            """最小 Request 替身：只实现 stream()，产出两个 chunk（共 10 字节）。"""
            async def stream(self):
                yield b"12345"
                yield b"67890"

        # limit=8 < 总长 10：读到第二个 chunk 即超限抛 413，验证不会整段读完才拒绝
        with pytest.raises(ApiError) as e:
            asyncio.run(_read_body_limited(FakeRequest(), 8, "请求体超限"))
        assert e.value.status_code == 413

        # limit=10 恰好等于总长：合法请求完整读出，不被误伤
        body = asyncio.run(_read_body_limited(FakeRequest(), 10, "请求体超限"))
        assert body == b"1234567890"

    def test_upload_read_is_bounded(self):
        """multipart 文件也只读到 max+1 字节，超限不再整段读入内存。"""
        import asyncio
        import io
        from types import SimpleNamespace

        from starlette.datastructures import UploadFile

        from app.api.detect import _read_upload

        # 构造 100 字节的 UploadFile；settings 用 SimpleNamespace 只提供 _read_upload 需要的两个字段
        upload = UploadFile(file=io.BytesIO(b"x" * 100), filename="big.jpg", size=100)
        settings = SimpleNamespace(max_upload_bytes=50, max_upload_mb=50 / 1024 / 1024)
        # 只读 max+1=51 字节即判定 413：超大 multipart 文件不整段读入内存
        with pytest.raises(ApiError) as e:
            asyncio.run(_read_upload(upload, settings))
        assert e.value.status_code == 413

    def test_multipart_requires_content_length(self):
        """multipart 分支的传输层防护：缺 Content-Length / 非法值 / chunked（TE 头）
        一律在读体之前 400——Starlette 对文件分片落盘无大小上限，chunked 请求体会
        先整体写入临时盘才轮到有界读取拒绝，必须在进入表单解析前拦下。"""
        cases = [
            {"content-type": "multipart/form-data; boundary=x"},  # 缺 Content-Length
            {"content-type": "multipart/form-data; boundary=x", "content-length": "abc"},  # 非法值
            {  # 同时携带 TE 与 CL：按 chunked 处理，同样拒绝
                "content-type": "multipart/form-data; boundary=x",
                "content-length": "100",
                "transfer-encoding": "chunked",
            },
        ]
        for headers in cases:
            with pytest.raises(ApiError) as e:
                asyncio.run(_read_image_body(_bare_request(headers), Settings()))
            assert e.value.status_code == 400
            assert "Content-Length" in e.value.message

    def test_multipart_with_valid_content_length_passes_guard(self):
        """携带合法 Content-Length 且无 TE 的 multipart 请求通过传输层防护，
        进入表单解析；此处用「有表单但缺 file 字段」的完整请求体验证落点
        是缺字段 422 而非传输层 400。"""
        headers = {
            "content-type": "multipart/form-data; boundary=x",
            "content-length": "100",
        }
        # 最小合法 multipart：只有一个普通字段 notfile，没有 file 字段
        body = (
            b"--x\r\nContent-Disposition: form-data; name=\"notfile\"\r\n\r\nv\r\n--x--\r\n"
        )
        with pytest.raises(ApiError) as e:
            asyncio.run(_read_image_body(_bare_request(headers, body), Settings()))
        assert e.value.status_code == 422  # 缺 file 字段（非传输层 400）


class TestDetectPath:
    """单图路径识别接口：JSON 传入图片路径 / URL，不传文件，复用批量接口的引用拉取与安全策略。"""

    def test_absolute_local_path_inside_allowlist(self, monkeypatch, tmp_path):
        """白名单内绝对路径：200 且响应结构与 /detect 一致（尺寸/检出/耗时/版本/request_id/可视化）。"""
        imgs = tmp_path / "imgs"
        refs = make_batch_images(imgs, n_good=1, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir=str(imgs))
        with c:
            r = c.post(
                "/api/v1/detect/path",
                json={"image_path": refs[0]},
                headers={"X-Request-ID": "req-path-001"},
                params={"visualize": "true"},
            )
        assert r.status_code == 200
        body = r.json()
        assert body["code"] == 0 and body["message"] == "success"
        data = body["data"]
        assert data["image_width"] == 320 and data["image_height"] == 240
        assert data["model_version"]
        assert data["inference_time_ms"] > 0
        assert data["total_time_ms"] >= data["inference_time_ms"]
        assert data["request_id"] == "req-path-001"
        assert r.headers["X-Request-ID"] == "req-path-001"
        assert data["detections"]
        vis = data["visualization_base64"]
        assert vis and base64.b64decode(vis)[:8] == b"\x89PNG\r\n\x1a\n"

    def test_relative_path_and_file_url(self, monkeypatch, tmp_path):
        """相对路径按白名单根目录解析，file:// URL 同权：两种引用均可识别。"""
        imgs = tmp_path / "imgs"
        make_batch_images(imgs, n_good=1, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir=str(imgs))
        with c:
            r1 = c.post("/api/v1/detect/path", json={"image_path": "img000.jpg"})
            r2 = c.post(
                "/api/v1/detect/path",
                json={"image_path": (imgs / "img000.jpg").as_uri()},
            )
        assert r1.status_code == 200 and r1.json()["code"] == 0
        assert r2.status_code == 200 and r2.json()["code"] == 0

    def test_outside_allowlist_rejected(self, monkeypatch, tmp_path):
        """白名单目录外的真实图片 -> 400「不在允许目录」：不放开任意文件读取。"""
        imgs = tmp_path / "imgs"
        outside = tmp_path / "outside"
        make_batch_images(imgs, n_good=1, with_bad=False)
        refs = make_batch_images(outside, n_good=1, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir=str(imgs))
        with c:
            r = c.post("/api/v1/detect/path", json={"image_path": refs[0]})
        assert r.status_code == 400
        assert r.json()["code"] == 400
        assert "不在允许目录" in r.json()["message"]

    def test_no_local_whitelist_rejected(self, monkeypatch, tmp_path):
        """未配置本地白名单时本地路径一律拒绝 -> 400，不静默放行。"""
        refs = make_batch_images(tmp_path, n_good=1, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir="")
        with c:
            r = c.post("/api/v1/detect/path", json={"image_path": refs[0]})
        assert r.status_code == 400
        assert "白名单" in r.json()["message"]

    def test_url_ssrf_blocked(self, client):
        """http(s) URL 走批量同款 SSRF 策略：云元数据地址在连接前即被拒（400）。"""
        r = client.post(
            "/api/v1/detect/path",
            json={"image_path": "http://169.254.169.254/latest/meta-data/"},
        )
        assert r.status_code == 400
        assert "不允许" in r.json()["message"]

    def test_missing_file_rejected(self, monkeypatch, tmp_path):
        """白名单内但不存在的文件 -> 400。"""
        imgs = tmp_path / "imgs"
        imgs.mkdir()
        c, _ = build_client(monkeypatch, batch_local_dir=str(imgs))
        with c:
            r = c.post("/api/v1/detect/path", json={"image_path": "nope.jpg"})
        assert r.status_code == 400
        assert "不存在" in r.json()["message"]

    def test_corrupt_image_rejected(self, monkeypatch, tmp_path):
        """文件可读取但内容损坏 -> 422（与 /detect 相同的图片解码失败语义）。"""
        imgs = tmp_path / "imgs"
        refs = make_batch_images(imgs, n_good=0, with_bad=True)
        c, _ = build_client(monkeypatch, batch_local_dir=str(imgs))
        with c:
            r = c.post("/api/v1/detect/path", json={"image_path": refs[0]})
        assert r.status_code == 422
        assert r.json()["code"] == 422

    def test_oversize_rejected(self, monkeypatch, tmp_path):
        """图片超过单图大小上限 -> 413（与 /detect 共用 max_upload_mb）。"""
        imgs = tmp_path / "imgs"
        refs = make_batch_images(imgs, n_good=1, with_bad=False)
        c, _ = build_client(
            monkeypatch, batch_local_dir=str(imgs), max_upload_mb=0.001
        )
        with c:
            r = c.post("/api/v1/detect/path", json={"image_path": refs[0]})
        assert r.status_code == 413
        assert r.json()["code"] == 413

    def test_empty_path_rejected(self, monkeypatch, tmp_path):
        """空白路径 -> 400（引用为空属业务错误，区别于缺少字段的 422）。"""
        c, _ = build_client(monkeypatch, batch_local_dir=str(tmp_path))
        with c:
            r = c.post("/api/v1/detect/path", json={"image_path": "   "})
        assert r.status_code == 400
        assert "为空" in r.json()["message"]

    def test_invalid_body_rejected(self, client):
        """缺 image_path / 非字符串类型 -> 422（FastAPI 请求体校验）。"""
        r1 = client.post("/api/v1/detect/path", json={})
        r2 = client.post("/api/v1/detect/path", json={"image_path": 123})
        r3 = client.post("/api/v1/detect/path", json={"image_path": None})
        assert r1.status_code == 422
        assert r2.status_code == 422
        assert r3.status_code == 422

    def test_available_with_debug_disabled(self, monkeypatch, tmp_path):
        """调试台关闭后路径识别仍可用（属对外业务接口），/debug 为 404。"""
        imgs = tmp_path / "imgs"
        refs = make_batch_images(imgs, n_good=1, with_bad=False)
        c, _ = build_client(
            monkeypatch,
            batch_local_dir=str(imgs),
            debug_page_enabled="false",
        )
        with c:
            assert c.get("/debug").status_code == 404
            r = c.post("/api/v1/detect/path", json={"image_path": refs[0]})
        assert r.status_code == 200
        assert r.json()["code"] == 0


class TestDetectBatch:
    """V1.3 7.1：批量接口仅接收图片 URL / 路径引用列表（JSON），Worker 异步拉取。"""

    def test_batch_partial_success(self, monkeypatch, tmp_path):
        """2 张好图 + 1 张坏图 -> PARTIAL_SUCCESS，逐图错误码 422（V1.3 7.4）。"""
        refs = make_batch_images(tmp_path / "imgs")
        c, _ = build_client(monkeypatch, batch_local_dir=str(tmp_path / "imgs"))
        with c:
            r = c.post("/api/v1/detect/batch", json={"images": refs})
            assert r.status_code == 202
            submit = r.json()["data"]
            assert submit["accepted"] == 3
            assert submit["job_id"].startswith("job-")
            assert submit["poll_url"].endswith(submit["job_id"])

            done = _wait_done(c, submit["job_id"])
            assert done["status"] == "PARTIAL_SUCCESS"
            assert done["progress"] == {
                "total": 3, "processed": 3, "succeeded": 2, "failed": 1,
            }
            # summary 区分成功/失败计数（V1.3 7.4）
            assert done["summary"] == {"succeeded_count": 2, "failed_count": 1}
            by_ref = {res["filename"]: res for res in done["results"]}
            good = by_ref[refs[0]]
            assert good["status"] == "ok"
            assert good["image_width"] == 320
            assert good["image_id"] and good["detections"]
            bad = by_ref[[ref for ref in refs if ref.endswith("bad.jpg")][0]]
            assert bad["status"] == "failed"
            assert bad["error_code"] == 422  # 图片解码失败的独立错误码
            assert bad["error"]

    def test_batch_all_success(self, monkeypatch, tmp_path):
        """全好图基线用例：SUCCESS、summary 计数 2/0、逐图 status=ok（与 PARTIAL_SUCCESS 形成对照）。"""
        refs = make_batch_images(tmp_path / "imgs", n_good=2, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir=str(tmp_path / "imgs"))
        with c:
            r = c.post("/api/v1/detect/batch", json={"images": refs})
            done = _wait_done(c, r.json()["data"]["job_id"])
            assert done["status"] == "SUCCESS"
            assert done["summary"] == {"succeeded_count": 2, "failed_count": 0}
            assert all(res["status"] == "ok" for res in done["results"])

    def test_local_path_outside_allowlist_fails_per_image(self, monkeypatch, tmp_path):
        """白名单外的本地路径 -> 逐图失败（400），任务 PARTIAL_SUCCESS 而非整体 FAILED。"""
        inside = tmp_path / "inside"
        outside = tmp_path / "outside"
        refs = make_batch_images(inside, n_good=1, with_bad=False)
        make_batch_images(outside, n_good=1, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir=str(inside))
        with c:
            r = c.post(
                "/api/v1/detect/batch",
                json={"images": refs + [str(outside / "img000.jpg")]},
            )
            done = _wait_done(c, r.json()["data"]["job_id"])
            assert done["status"] == "PARTIAL_SUCCESS"
            failed = [res for res in done["results"] if res["status"] == "failed"]
            assert len(failed) == 1 and failed[0]["error_code"] == 400

    def test_over_limit_rejected(self, monkeypatch, tmp_path):
        """图片数超过 batch_max_images=2 -> 400，错误文案带上限数字（接口层数量校验，不建任务）。"""
        c, _ = build_client(
            monkeypatch, batch_max_images=2, batch_local_dir=str(tmp_path)
        )
        with c:
            r = c.post(
                "/api/v1/detect/batch",
                json={"images": ["x1.jpg", "x2.jpg", "x3.jpg"]},
            )
        assert r.status_code == 400
        assert "不超过 2" in r.json()["message"]

    def test_empty_images_rejected(self, client):
        """images=[] -> 400：空列表不建任务（「至少一张」的业务约束）。"""
        r = client.post("/api/v1/detect/batch", json={"images": []})
        assert r.status_code == 400

    def test_invalid_body_rejected(self, client):
        """非法请求体矩阵 -> 422：非 JSON 文本、缺 images 字段、images 元素非字符串（pydantic 校验兜底）。"""
        # 非 JSON 结构 / 缺少 images 字段 -> 422（请求校验）
        r1 = client.post(
            "/api/v1/detect/batch",
            content="not-json",
            headers={"Content-Type": "application/json"},
        )
        assert r1.status_code == 422
        r2 = client.post("/api/v1/detect/batch", json={"foo": "bar"})
        assert r2.status_code == 422
        # images 含非字符串 -> 422
        r3 = client.post("/api/v1/detect/batch", json={"images": [123]})
        assert r3.status_code == 422

    def test_request_body_too_large(self, monkeypatch):
        """请求体超过批量上限 -> 413（V1.3 7.2：应用层兜底，网关为第一道防线）。"""
        c, _ = build_client(monkeypatch, batch_max_request_mb=0.001)  # ~1 KB
        # 请求体明显超过 1 KB（10 个长 URL 引用）
        big_refs = [f"http://storage.local/prefix-{i}/" + "x" * 240 for i in range(10)]
        with c:
            r = c.post("/api/v1/detect/batch", json={"images": big_refs})
        assert r.status_code == 413
        assert r.json()["code"] == 413

    def test_request_id_stored_on_job(self, monkeypatch, tmp_path):
        """批量任务记录提交请求的 request_id（设计文档 7.4：审计关联）。"""
        refs = make_batch_images(tmp_path / "imgs", n_good=1, with_bad=False)
        c, _ = build_client(monkeypatch, batch_local_dir=str(tmp_path / "imgs"))
        with c:
            r = c.post(
                "/api/v1/detect/batch",
                json={"images": refs},
                headers={"X-Request-ID": "req-batch-trace-001"},
            )
            assert r.headers["X-Request-ID"] == "req-batch-trace-001"
            done = _wait_done(c, r.json()["data"]["job_id"])
        assert done["request_id"] == "req-batch-trace-001"

    def test_job_not_found(self, client):
        """不存在的 job_id 轮询 -> 404：管理器 get 返回 None 时接口层的约定错误码。"""
        r = client.get("/api/v1/detect/batch/job-nonexistent")
        assert r.status_code == 404
        assert r.json()["code"] == 404

    def test_429_concurrency_limit(self, monkeypatch, tmp_path):
        """并发额度：上限压到 1，检测器 detect 被替换成慢 0.5s 版本拖住首个任务，第二次提交 -> 429；
        首个任务随后仍能正常完成——限额拒绝的是新提交，不影响在跑任务。
        """
        import time as _time

        imgs = tmp_path / "imgs"
        refs = make_batch_images(imgs, n_good=1, with_bad=False)
        c, app = build_client(
            monkeypatch,
            batch_max_active_jobs=1,
            batch_local_dir=str(imgs),
        )
        detector = app.state.detector
        orig = detector.detect

        # 注入点：直接替换 app.state.detector.detect（mock 后端的推理入口），拖长首个任务的处理时间，
        # 制造「首个任务占用并发额度」的时序窗口；不改管理器内部，验证的是真实 submit 的 429 判定
        def slow_detect(image):
            _time.sleep(0.5)
            return orig(image)

        detector.detect = slow_detect
        with c:
            r1 = c.post("/api/v1/detect/batch", json={"images": refs})
            assert r1.status_code == 202
            r2 = c.post("/api/v1/detect/batch", json={"images": refs})
            assert r2.status_code == 429
            assert r2.json()["code"] == 429
            # 第一个任务最终能完成
            done = _wait_done(c, r1.json()["data"]["job_id"])
            assert done["status"] == "SUCCESS"


class TestBatchRestartRecovery:
    """设计文档 V1.3 7.4：服务重启后未完成任务统一置 FAILED（原因：服务重启）。"""

    def test_unfinished_marked_failed_after_restart(self, tmp_path):
        """绕过 HTTP 层直接构造三种落盘状态（PROCESSING / SUCCESS / PARTIAL_SUCCESS），再用新管理器实例
        从同一状态目录恢复：未完成 -> FAILED（error 固定「服务重启」），两个终态原样保留。"""
        from app.config import Settings
        from app.services.batch import (
            RESTART_ERROR,
            STATUS_FAILED,
            STATUS_PARTIAL_SUCCESS,
            STATUS_PROCESSING,
            STATUS_SUCCESS,
            BatchJob,
            BatchJobManager,
        )

        # 状态目录指向 tmp_path：与真实 data/ 隔离；m1、m2 共用同一目录，即模拟「重启」前后
        settings = Settings(backend="mock", batch_state_dir=str(tmp_path))
        # runner 注入空函数：本用例只验证恢复状态机，不触发推理；直接用 _persist 造三种状态
        m1 = BatchJobManager(runner=lambda f, d: {}, settings=settings)

        running = BatchJob(job_id="job-restart-running", accepted=3, total=3)
        running.status = STATUS_PROCESSING
        running.processed = 1
        finished = BatchJob(job_id="job-restart-done", accepted=1, total=1)
        finished.status = STATUS_SUCCESS
        finished.processed = finished.succeeded = 1
        partial = BatchJob(job_id="job-restart-partial", accepted=2, total=2)
        partial.status = STATUS_PARTIAL_SUCCESS  # PARTIAL_SUCCESS 属终态，重启后原样保留
        partial.processed = partial.total = 2
        partial.succeeded, partial.failed = 1, 1
        m1._persist(running)
        m1._persist(finished)
        m1._persist(partial)

        # 模拟服务重启：新管理器实例从落盘状态恢复
        m2 = BatchJobManager(runner=lambda f, d: {}, settings=settings)
        rec_running = m2.get("job-restart-running")
        assert rec_running.status == STATUS_FAILED
        assert rec_running.error == RESTART_ERROR == "服务重启"
        assert rec_running.to_dict()["results"] is not None  # FAILED 属终态，可见结果清单

        rec_done = m2.get("job-restart-done")
        assert rec_done.status == STATUS_SUCCESS  # 已完成任务原样保留

        rec_partial = m2.get("job-restart-partial")
        assert rec_partial.status == STATUS_PARTIAL_SUCCESS  # 部分成功也是终态

    def test_api_returns_failed_job_after_recreate(self, monkeypatch, tmp_path):
        """提交任务 -> 重建应用（等价重启）-> 轮询到 FAILED（服务重启）。"""
        imgs = tmp_path / "imgs"
        refs = make_batch_images(imgs, n_good=1, with_bad=False)
        c, _ = build_client(
            monkeypatch,
            batch_state_dir=str(tmp_path / "state"),
            batch_local_dir=str(imgs),
        )
        with c:
            r = c.post("/api/v1/detect/batch", json={"images": refs})
            job_id = r.json()["data"]["job_id"]
        # 篡改落盘状态为未完成，模拟重启时任务被中断
        state_file = tmp_path / "state" / f"{job_id}.json"
        state = json.loads(state_file.read_text(encoding="utf-8"))
        state["status"] = "PROCESSING"
        state_file.write_text(json.dumps(state), encoding="utf-8")

        c2, _ = build_client(
            monkeypatch,
            batch_state_dir=str(tmp_path / "state"),
            batch_local_dir=str(imgs),
        )
        with c2:
            r2 = c2.get(f"/api/v1/detect/batch/{job_id}")
            assert r2.status_code == 200
            data = r2.json()["data"]
            assert data["status"] == "FAILED"
            assert data["error"] == "服务重启"
