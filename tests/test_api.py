"""API 集成测试：单图 / 批量 / health / model info / 错误码（设计文档 7.1、7.2）。"""
from __future__ import annotations

import base64
import time

from tests.conftest import build_client, make_suitcase_image


def _upload_tuple(name: str, data: bytes):
    """单图接口的 multipart 字段名是 file。"""
    return ("file", (name, data, "image/jpeg"))


def _batch_tuple(name: str, data: bytes):
    """批量接口的 multipart 字段名是 files。"""
    return ("files", (name, data, "image/jpeg"))


class TestBasicEndpoints:
    def test_health(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        body = r.json()
        assert body["code"] == 0 and body["data"]["status"] == "ok"
        assert body["data"]["backend"] == "mock"

    def test_model_info(self, client):
        r = client.get("/api/v1/model/info")
        assert r.status_code == 200
        info = r.json()["data"]
        assert info["class_count"] == 12
        names = [c["name"] for c in info["classes"]]
        assert names[0] == "suitcase_body" and "wheel" in names
        first_batch = [c for c in info["classes"] if c["first_batch"]]
        assert len(first_batch) == 7  # 设计文档第 11 节首批类别

    def test_openapi_docs_available(self, client):
        assert client.get("/docs").status_code == 200


class TestDetectSingle:
    def test_success(self, client, sample_jpeg):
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
        r = client.post(
            "/api/v1/detect",
            files=[_upload_tuple("a.jpg", sample_jpeg)],
            headers={"X-Request-ID": "req-my-trace-001"},
        )
        assert r.status_code == 200
        assert r.json()["data"]["request_id"] == "req-my-trace-001"
        assert r.headers["X-Request-ID"] == "req-my-trace-001"

    def test_visualize(self, client, sample_jpeg):
        r = client.post(
            "/api/v1/detect",
            files=[_upload_tuple("a.jpg", sample_jpeg)],
            params={"visualize": "true"},
        )
        assert r.status_code == 200
        vis = r.json()["data"]["visualization_base64"]
        assert vis and base64.b64decode(vis)[:8] == b"\x89PNG\r\n\x1a\n"

    def test_png_also_accepted(self, client, sample_png):
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("a.png", sample_png, "image/png"))],
        )
        assert r.status_code == 200

    def test_415_unsupported_format(self, client):
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("note.txt", b"hello world", "text/plain"))],
        )
        assert r.status_code == 415
        body = r.json()
        assert body["code"] == 415 and body["data"] is None and body["message"]

    def test_422_corrupt_jpeg(self, client):
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("bad.jpg", b"\xff\xd8\xff\xe0 broken", "image/jpeg"))],
        )
        assert r.status_code == 422
        assert r.json()["code"] == 422

    def test_413_file_too_large(self, monkeypatch, sample_jpeg):
        c, _ = build_client(monkeypatch, max_upload_mb=0.001)
        with c:
            r = c.post("/api/v1/detect", files=[_upload_tuple("big.jpg", sample_jpeg)])
        assert r.status_code == 413
        assert r.json()["code"] == 413

    def test_400_empty_body(self, client):
        r = client.post("/api/v1/detect")
        assert r.status_code == 422  # 缺少必需的 file 字段（请求校验）
        assert r.json()["code"] == 422

    def test_association_toggle(self, monkeypatch, sample_jpeg):
        # 默认关闭：suitcase_id 全部为 0（第一版占位语义）
        c1, _ = build_client(monkeypatch)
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
            assert by_name["wheel"]["suitcase_id"] == 1
            assert by_name["telescopic_handle"]["suitcase_id"] == 1


class TestDetectBatch:
    def _wait_done(self, client, job_id: str, timeout: float = 15.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = client.get(f"/api/v1/detect/batch/{job_id}")
            assert r.status_code == 200
            data = r.json()["data"]
            if data["status"] == "SUCCESS":
                return data
            time.sleep(0.1)
        raise AssertionError("批量任务超时未完成")

    def test_batch_flow(self, client):
        files = [
            _batch_tuple("a.jpg", make_suitcase_image(320, 240)),
            _batch_tuple("b.jpg", make_suitcase_image(480, 360)),
            _batch_tuple("bad.jpg", b"\xff\xd8\xff\xe0 broken"),
        ]
        r = client.post("/api/v1/detect/batch", files=files)
        assert r.status_code == 202
        body = r.json()
        assert body["code"] == 0
        submit = body["data"]
        assert submit["accepted"] == 3
        assert submit["job_id"].startswith("job-")
        assert submit["poll_url"].endswith(submit["job_id"])

        done = self._wait_done(client, submit["job_id"])
        assert done["progress"] == {"total": 3, "processed": 3, "succeeded": 2, "failed": 1}
        by_name = {res["filename"]: res for res in done["results"]}
        assert by_name["a.jpg"]["status"] == "ok"
        assert by_name["a.jpg"]["image_width"] == 320
        assert by_name["a.jpg"]["detections"]
        assert by_name["bad.jpg"]["status"] == "failed"
        assert by_name["bad.jpg"]["error"]

    def test_over_limit_rejected(self, monkeypatch):
        c, _ = build_client(monkeypatch, batch_max_images=2)
        with c:
            files = [
                _batch_tuple(f"{i}.jpg", make_suitcase_image(64, 48)) for i in range(3)
            ]
            r = c.post("/api/v1/detect/batch", files=files)
        assert r.status_code == 400
        assert "不超过 2" in r.json()["message"]

    def test_job_not_found(self, client):
        r = client.get("/api/v1/detect/batch/job-nonexistent")
        assert r.status_code == 404
        assert r.json()["code"] == 404

    def test_429_concurrency_limit(self, monkeypatch):
        import time as _time

        c, app = build_client(monkeypatch, batch_max_active_jobs=1)
        detector = app.state.detector
        orig = detector.detect

        def slow_detect(image):
            _time.sleep(0.5)
            return orig(image)

        detector.detect = slow_detect
        with c:
            r1 = c.post(
                "/api/v1/detect/batch",
                files=[_batch_tuple("a.jpg", make_suitcase_image(64, 48))],
            )
            assert r1.status_code == 202
            r2 = c.post(
                "/api/v1/detect/batch",
                files=[_batch_tuple("b.jpg", make_suitcase_image(64, 48))],
            )
            assert r2.status_code == 429
            assert r2.json()["code"] == 429
            # 第一个任务最终能完成
            done = self._wait_done(c, r1.json()["data"]["job_id"])
            assert done["status"] == "SUCCESS"


class TestBatchRestartRecovery:
    """设计文档 V1.2 7.4：服务重启后未完成任务统一置 FAILED（原因：服务重启）。"""

    def test_unfinished_marked_failed_after_restart(self, tmp_path):
        from app.config import Settings
        from app.services.batch import (
            RESTART_ERROR,
            STATUS_FAILED,
            STATUS_PROCESSING,
            STATUS_SUCCESS,
            BatchJob,
            BatchJobManager,
        )

        settings = Settings(backend="mock", batch_state_dir=str(tmp_path))
        m1 = BatchJobManager(runner=lambda f, d: {}, settings=settings)

        running = BatchJob(job_id="job-restart-running", accepted=3, total=3)
        running.status = STATUS_PROCESSING
        running.processed = 1
        finished = BatchJob(job_id="job-restart-done", accepted=1, total=1)
        finished.status = STATUS_SUCCESS
        finished.processed = finished.succeeded = 1
        m1._persist(running)
        m1._persist(finished)

        # 模拟服务重启：新管理器实例从落盘状态恢复
        m2 = BatchJobManager(runner=lambda f, d: {}, settings=settings)
        rec_running = m2.get("job-restart-running")
        assert rec_running.status == STATUS_FAILED
        assert rec_running.error == RESTART_ERROR == "服务重启"
        assert rec_running.to_dict()["results"] is not None  # FAILED 属终态，可见结果清单

        rec_done = m2.get("job-restart-done")
        assert rec_done.status == STATUS_SUCCESS  # 已完成任务原样保留

    def test_api_returns_failed_job_after_recreate(self, monkeypatch, tmp_path):
        """提交任务 -> 重建应用（等价重启）-> 轮询到 FAILED（服务重启）。"""
        import json as _json

        c, _ = build_client(monkeypatch, batch_state_dir=str(tmp_path))
        with c:
            r = c.post(
                "/api/v1/detect/batch",
                files=[_batch_tuple("a.jpg", make_suitcase_image(64, 48))],
            )
            job_id = r.json()["data"]["job_id"]
        # 篡改落盘状态为未完成，模拟重启时任务被中断
        state_file = tmp_path / f"{job_id}.json"
        state = _json.loads(state_file.read_text(encoding="utf-8"))
        state["status"] = "PROCESSING"
        state_file.write_text(_json.dumps(state), encoding="utf-8")

        c2, _ = build_client(monkeypatch, batch_state_dir=str(tmp_path))
        with c2:
            r2 = c2.get(f"/api/v1/detect/batch/{job_id}")
            assert r2.status_code == 200
            data = r2.json()["data"]
            assert data["status"] == "FAILED"
            assert data["error"] == "服务重启"
