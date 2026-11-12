"""调试台测试：页面、环境探测、数据集读取（含越界拒绝）、参数覆盖推理、脚本任务生命周期。

脚本任务用注入的 ``command_builder`` 换成 tiny python 片段，不真的跑训练——
真跑会拖进 ultralytics 与数据集依赖，测试要的是「启动 / 拉日志 / 停止 / 状态机」本身。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from app.config import Settings
from app.schemas.debug import DebugTaskRequest
from app.services.debug_jobs import (
    STATUS_CANCELLED,
    STATUS_SUCCEEDED,
    DebugJobManager,
)
from tests.conftest import build_client, make_suitcase_image


def _write_dataset(root: Path) -> None:
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    (images / "batch01_0001.jpg").write_bytes(make_suitcase_image(320, 240))
    (labels / "batch01_0001.txt").write_text(
        "0 0.5 0.5 0.4 0.6\n3 0.30 0.90 0.10 0.10\n", encoding="utf-8"
    )


@pytest.fixture
def debug_client(monkeypatch, tmp_path):
    dataset = tmp_path / "datasets"
    _write_dataset(dataset)
    client, app = build_client(
        monkeypatch,
        debug_dataset_dir=str(dataset),
        debug_job_dir=str(tmp_path / "jobs"),
    )
    return client, app, dataset


def _wait_finished(manager: DebugJobManager, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = manager.get(job_id)
        assert job is not None
        data = job.to_dict(cursor=0)
        if data["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            return data
        time.sleep(0.05)
    raise AssertionError("调试任务超时未结束")


class TestDebugPage:
    def test_page_served(self, debug_client):
        client, _, _ = debug_client
        res = client.get("/debug")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "调试台" in res.text
        # 页面自包含：不引用外部 CDN（内网/离线环境也要能打开）
        assert "http://" not in res.text and "https://" not in res.text

    def test_disabled(self, monkeypatch):
        client, _ = build_client(monkeypatch, debug_page_enabled="false")
        assert client.get("/debug").status_code == 404
        assert client.get("/api/v1/debug/env").status_code == 404


class TestLocalOnlyGuard:
    """调试台本机限制：非回环客户端 403，开关可放行。"""

    def _request(self, host: str, settings, headers=None):
        from types import SimpleNamespace

        from fastapi import Request

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": headers or [],
            "query_string": b"",
            "client": (host, 12345),
            "app": SimpleNamespace(state=SimpleNamespace(settings=settings)),
        }
        return Request(scope)

    def test_remote_client_forbidden(self):
        from app.api.debug import _local_only
        from app.config import Settings
        from app.errors import ApiError

        with pytest.raises(ApiError) as ei:
            _local_only(self._request("10.0.0.5", Settings(debug_allow_remote=False)))
        assert ei.value.status_code == 403
        assert "仅允许本机" in ei.value.message

    def test_loopback_and_testclient_allowed(self):
        from app.api.debug import _local_only
        from app.config import Settings

        settings = Settings(debug_allow_remote=False)
        for host in (
            "127.0.0.1",
            "::1",
            "0:0:0:0:0:0:0:1",
            "::ffff:127.0.0.1",
            "testclient",
        ):
            _local_only(self._request(host, settings))

    def test_forwarded_remote_forbidden(self):
        """反向代理以回环连接时，X-Forwarded-For 里的远程客户端仍被拒绝。"""
        from app.api.debug import _local_only
        from app.config import Settings
        from app.errors import ApiError

        req = self._request(
            "127.0.0.1",
            Settings(debug_allow_remote=False),
            headers=[(b"x-forwarded-for", b"203.0.113.9")],
        )
        with pytest.raises(ApiError) as ei:
            _local_only(req)
        assert ei.value.status_code == 403
        assert "X-Forwarded-For" in ei.value.message

    def test_forwarded_loopback_allowed(self):
        from app.api.debug import _local_only
        from app.config import Settings

        req = self._request(
            "127.0.0.1",
            Settings(debug_allow_remote=False),
            headers=[(b"x-forwarded-for", b"127.0.0.1, ::1")],
        )
        _local_only(req)

    def test_allow_remote_flag_opens_access(self):
        from app.api.debug import _local_only
        from app.config import Settings

        _local_only(self._request("10.0.0.5", Settings(debug_allow_remote=True)))
        # 开关放行后不再检查 X-Forwarded-For
        _local_only(
            self._request(
                "10.0.0.5",
                Settings(debug_allow_remote=True),
                headers=[(b"x-forwarded-for", b"203.0.113.9")],
            )
        )

    def test_router_dependency_applied_to_remote_client(self, monkeypatch):
        """验证 403 是路由级依赖生效，而不只是 _local_only 单测通过。"""
        from fastapi.testclient import TestClient

        _, app = build_client(monkeypatch)
        remote = TestClient(app, client=("10.0.0.5", 12345))
        with remote:
            r = remote.get("/debug")
            assert r.status_code == 403
            assert r.json()["code"] == 403
            assert remote.get("/api/v1/debug/env").status_code == 403


class TestEnvAndDataset:
    def test_env(self, debug_client):
        client, _, _ = debug_client
        data = client.get("/api/v1/debug/env").json()["data"]
        assert data["server"]["backend"] == "mock"
        assert len(data["classes"]) == 7
        assert data["classes"][0]["name"] == "suitcase_body"
        assert data["dataset"]["flat_images"] == 1
        assert data["dataset"]["labeled"] == 1
        assert "ultralytics" in data["packages"]
        assert data["debug"]["max_running_jobs"] >= 1

    def test_dataset_list_and_label(self, debug_client):
        client, _, _ = debug_client
        listing = client.get("/api/v1/debug/dataset/images").json()["data"]
        assert listing["total"] == 1
        item = listing["items"][0]
        assert item["path"] == "batch01_0001.jpg"
        assert item["has_label"] is True and item["label_lines"] == 2

        label = client.get(
            "/api/v1/debug/dataset/label", params={"path": item["path"]}
        ).json()["data"]
        assert label["exists"] is True
        assert [b["class_id"] for b in label["boxes"]] == [0, 3]

    def test_dataset_image_bytes(self, debug_client):
        client, _, _ = debug_client
        res = client.get(
            "/api/v1/debug/dataset/image", params={"path": "batch01_0001.jpg"}
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("image/")
        assert len(res.content) > 100

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("../../app/main.py", 422),  # 含 .. 直接拒绝（目录穿越校验先于后缀校验）
            ("../batch01_0001.jpg", 422),  # 同样越界
            ("/etc/passwd", 415),  # Windows 下不是绝对路径，落到后缀校验
            ("batch01_9999.jpg", 404),  # 目录内不存在
        ],
    )
    def test_dataset_path_rejected(self, debug_client, path, expected):
        client, _, _ = debug_client
        res = client.get("/api/v1/debug/dataset/image", params={"path": path})
        assert res.status_code == expected


class TestDebugInfer:
    def test_upload_with_overrides(self, debug_client):
        client, app, _ = debug_client
        files = {"file": ("a.jpg", make_suitcase_image(), "image/jpeg")}
        data = {"conf": "0.6", "iou": "0.5"}
        body = client.post("/api/v1/debug/infer", files=files, data=data).json()["data"]

        assert body["source"]["kind"] == "upload"
        assert body["detector"]["conf_threshold"] == 0.6
        assert body["detector"]["iou_threshold"] == 0.5
        assert body["detector"]["cache_hit"] is False
        assert body["result"]["detections"]
        assert body["detections_by_class"]["suitcase_body"] == 1
        # 参数覆盖只作用于调试副本：服务主检测器的设置必须原样不动
        assert app.state.settings.conf_threshold == 0.25
        assert app.state.detector.settings.conf_threshold == 0.25

    def test_cache_hit_on_same_params(self, debug_client):
        client, _, _ = debug_client
        payload = {"conf": "0.4", "iou": "0.6"}
        first = client.post(
            "/api/v1/debug/infer",
            files={"file": ("a.jpg", make_suitcase_image(), "image/jpeg")},
            data=payload,
        ).json()["data"]
        second = client.post(
            "/api/v1/debug/infer",
            files={"file": ("b.jpg", make_suitcase_image(), "image/jpeg")},
            data=payload,
        ).json()["data"]
        assert first["detector"]["cache_hit"] is False
        assert second["detector"]["cache_hit"] is True
        assert second["cache"]["size"] == 1

        cleared = client.post("/api/v1/debug/detectors/reload").json()["data"]
        assert cleared["cleared"] == 1

    def test_dataset_source(self, debug_client):
        client, _, _ = debug_client
        body = client.post(
            "/api/v1/debug/infer", data={"dataset_path": "batch01_0001.jpg"}
        ).json()["data"]
        assert body["source"] == {"kind": "dataset", "name": "batch01_0001.jpg"}
        assert body["result"]["detections"]

    def test_missing_source(self, debug_client):
        client, _, _ = debug_client
        res = client.post("/api/v1/debug/infer", data={"conf": "0.3"})
        assert res.status_code == 400
        assert "上传图片" in res.json()["message"]

    def test_conf_out_of_range(self, debug_client):
        client, _, _ = debug_client
        res = client.post(
            "/api/v1/debug/infer",
            files={"file": ("a.jpg", make_suitcase_image(), "image/jpeg")},
            data={"conf": "1.5"},
        )
        assert res.status_code == 422


class TestTaskApi:
    def test_empty_list(self, debug_client):
        client, _, _ = debug_client
        assert client.get("/api/v1/debug/tasks").json()["data"] == []

    def test_task_not_found(self, debug_client):
        client, _, _ = debug_client
        assert client.get("/api/v1/debug/tasks/dbg-missing").status_code == 404
        assert client.post("/api/v1/debug/tasks/dbg-missing/stop").status_code == 404

    @pytest.mark.parametrize(
        "payload",
        [
            {"kind": "train", "epochs": 0},
            {"kind": "train", "epochs": 1000},
            {"kind": "train", "device": "tpu"},
            {"kind": "export", "weights": "../../etc/passwd.pt"},
            {"kind": "unknown"},
        ],
    )
    def test_invalid_payload(self, debug_client, payload):
        client, _, _ = debug_client
        assert client.post("/api/v1/debug/tasks", json=payload).status_code == 422


def _cmd_print(req, python_executable=None):
    return [sys.executable, "-u", "-c", "print('hello-1'); print('hello-2')"]


def _cmd_sleep(req, python_executable=None):
    return [sys.executable, "-u", "-c", "import time; print('start', flush=True); time.sleep(60)"]


class TestJobManager:
    def test_success_and_log_cursor(self, tmp_path):
        settings = Settings(debug_job_dir=str(tmp_path / "jobs"), debug_max_running_jobs=1)
        manager = DebugJobManager(settings, command_builder=_cmd_print)
        try:
            job = manager.start(DebugTaskRequest(kind="train", epochs=1))
            data = _wait_finished(manager, job.job_id)
            assert data["status"] == STATUS_SUCCEEDED
            assert data["exit_code"] == 0
            assert any("hello-1" in line for line in data["lines"])
            assert data["next_cursor"] == data["total_lines"]
            log_path = tmp_path / "jobs" / f"{job.job_id}.log"
            assert log_path.exists()
            # 下载端点走 FileResponse 流式返回，这里验证 manager 给出的是落盘文件
            assert manager.log_file(job.job_id) == log_path
            from app.errors import ApiError

            with pytest.raises(ApiError):
                manager.log_file("dbg-missing")

            # cursor 语义：取过的不再重复返回
            later = manager.get(job.job_id).to_dict(cursor=data["next_cursor"])
            assert later["lines"] == []
        finally:
            manager.shutdown()

    def test_stop_kills_process(self, tmp_path):
        settings = Settings(debug_job_dir=str(tmp_path / "jobs"), debug_max_running_jobs=1)
        manager = DebugJobManager(settings, command_builder=_cmd_sleep)
        try:
            job = manager.start(DebugTaskRequest(kind="train"))
            # 等子进程真的起来（否则 stop 走的是「进程尚未登记」分支）
            deadline = time.time() + 20
            while time.time() < deadline and not any(
                "start" in line for line in manager.get(job.job_id).lines
            ):
                time.sleep(0.05)
            manager.stop(job.job_id)
            data = _wait_finished(manager, job.job_id)
            assert data["status"] == STATUS_CANCELLED
            assert data["finished_at"] is not None
        finally:
            manager.shutdown()

    def test_concurrency_limit(self, tmp_path):
        from app.errors import ApiError

        settings = Settings(debug_job_dir=str(tmp_path / "jobs"), debug_max_running_jobs=1)
        manager = DebugJobManager(settings, command_builder=_cmd_sleep)
        try:
            first = manager.start(DebugTaskRequest(kind="train"))
            with pytest.raises(ApiError) as exc:
                manager.start(DebugTaskRequest(kind="train"))
            assert exc.value.status_code == 429
            manager.stop(first.job_id)
        finally:
            manager.shutdown()
