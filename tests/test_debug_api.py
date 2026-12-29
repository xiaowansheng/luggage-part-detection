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
from app.services import debug_infer
from app.services.debug_jobs import (
    STATUS_CANCELLED,
    STATUS_SUCCEEDED,
    DebugJobManager,
)
from app.services.detector import MockDetector
from tests.conftest import build_client, make_suitcase_image


def _write_dataset(root: Path) -> None:
    """在 root 下造最小 YOLO 数据集：images/ 一张行李箱图，labels/ 同名 .txt（2 个 GT 框：类 0 箱体、类 3 轮子）。"""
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
    """函数级 fixture：返回 (client, app, dataset) 三元组。

    数据集与任务目录都指向 tmp_path，经 build_client 的环境变量覆盖生效——
    调试台读写的 datasets/、jobs/ 与仓库真实目录完全隔离，随用例结束丢弃。
    """
    dataset = tmp_path / "datasets"
    _write_dataset(dataset)
    client, app = build_client(
        monkeypatch,
        debug_dataset_dir=str(dataset),
        debug_job_dir=str(tmp_path / "jobs"),
    )
    return client, app, dataset


def _wait_finished(manager: DebugJobManager, job_id: str, timeout: float = 30.0) -> dict:
    """轮询任务直到终态（SUCCEEDED / FAILED / CANCELLED），返回从 cursor=0 起的全量快照。"""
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
    """调试台页面与总开关：页面自包含可离线打开；SUITCASE_DEBUG_PAGE_ENABLED=false 时整组路由不注册。"""
    def test_page_served(self, debug_client):
        """GET /debug 返回含「调试台」的 HTML；断言响应不含 http(s):// 外链——内网/离线环境也要能打开。"""
        client, _, _ = debug_client
        res = client.get("/debug")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "调试台" in res.text
        # 页面自包含：不引用外部 CDN（内网/离线环境也要能打开）
        assert "http://" not in res.text and "https://" not in res.text

    def test_disabled(self, monkeypatch):
        """开关关闭时页面与 /api/v1/debug/env 均 404：路由在 create_app 时就不注册，而非运行时拒绝。"""
        client, _ = build_client(monkeypatch, debug_page_enabled="false")
        assert client.get("/debug").status_code == 404
        assert client.get("/api/v1/debug/env").status_code == 404


class TestLocalOnlyGuard:
    """调试台本机限制：非回环客户端 403，开关可放行。"""

    def _request(self, host: str, settings, headers=None):
        """构造最小 ASGI scope 的 Request 替身：只填 client.host、可选 X-Forwarded-For 与 settings。

        不起真实服务，专注覆盖 _local_only 的判定分支；settings 原样挂到 scope 的 app.state。
        """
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
        """client.host 为内网 IP -> 403，message 指明「仅允许本机」并提示放行开关。"""
        from app.api.debug import _local_only
        from app.config import Settings
        from app.errors import ApiError

        with pytest.raises(ApiError) as ei:
            _local_only(self._request("10.0.0.5", Settings(debug_allow_remote=False)))
        assert ei.value.status_code == 403
        assert "仅允许本机" in ei.value.message

    def test_loopback_and_testclient_allowed(self):
        """各种「本机」形态都放行：IPv4 回环、IPv6 全写、IPv4-mapped 与 TestClient 伪主机名。"""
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
        """X-Forwarded-For 全为回环地址（代理自身链路）时不误伤：该头只用于额外拒绝，不用于放行。"""
        from app.api.debug import _local_only
        from app.config import Settings

        req = self._request(
            "127.0.0.1",
            Settings(debug_allow_remote=False),
            headers=[(b"x-forwarded-for", b"127.0.0.1, ::1")],
        )
        _local_only(req)

    def test_allow_remote_flag_opens_access(self):
        """debug_allow_remote=true 显式豁免：远程 client.host 与伪造 XFF 都直接放行（生产环境慎开）。"""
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
        # TestClient 用 client=(host, port) 伪造请求来源，让路由级依赖 _local_only 真正走到 403 分支
        remote = TestClient(app, client=("10.0.0.5", 12345))
        with remote:
            r = remote.get("/debug")
            assert r.status_code == 403
            assert r.json()["code"] == 403
            assert remote.get("/api/v1/debug/env").status_code == 403


class TestEnvAndDataset:
    """环境快照与数据集读取：env 聚合依赖/类别/数据集信息，dataset 三端点含越界与后缀防护。"""
    def test_env(self, debug_client):
        """环境快照字段齐全：backend=mock、15 类、数据集统计、依赖包与并发上限——页面信息栏的数据源。"""
        client, _, _ = debug_client
        data = client.get("/api/v1/debug/env").json()["data"]
        assert data["server"]["backend"] == "mock"
        assert len(data["classes"]) == 15
        assert data["classes"][0]["name"] == "suitcase_body"
        assert data["dataset"]["flat_images"] == 1
        assert data["dataset"]["labeled"] == 1
        assert "ultralytics" in data["packages"]
        assert data["debug"]["max_running_jobs"] >= 1

    def test_dataset_list_and_label(self, debug_client):
        """列表端点带 has_label / label_lines（挑样本用）；label 端点按类 id 返回 2 个 GT 框（0 箱体、3 轮子）。"""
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
        """图片端点返回 image/* 二进制且非空（页面 <img> 直接引用做预览）。"""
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
        """数据集路径校验拒绝矩阵：path 为恶意/越界/不存在的路径，expected 为期望状态码。

        含 .. 的相对路径先于后缀校验直接 422（目录穿越）；/etc/passwd 在 Windows 上不是
        绝对路径也无后缀，落到后缀白名单 415；白名单目录内不存在的文件 404。
        """
        client, _, _ = debug_client
        res = client.get("/api/v1/debug/dataset/image", params={"path": path})
        assert res.status_code == expected


class TestDebugInfer:
    """调试推理：conf/iou 等覆盖只作用于独立的调试检测器（按参数签名缓存），主检测器与全局配置不受影响。"""
    def test_upload_with_overrides(self, debug_client):
        """上传图片 + conf/iou 覆盖：响应回显生效阈值、cache_hit=False 与按类计数；
        关键断言：app.state.settings 与主检测器的 conf_threshold 仍是默认 0.25——覆盖不串到服务链路。"""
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
        """缓存键只看参数签名：换文件名（同图同参数）后第二次 cache_hit=True、cache.size=1；
        reload 端点清空缓存（cleared=1），对应「训练出新权重后重新发现」的入口。"""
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

    def test_cache_miss_warms_up_detector(self, debug_client, monkeypatch):
        """缓存未命中构造新检测器后立即预热，命中不重复预热：首跑初始化成本留在构造期，不污染推理均值。"""
        client, _, _ = debug_client
        calls = []
        real_warmup = debug_infer.warmup_detector

        def _spy(detector, runs=2):
            calls.append(detector)
            return real_warmup(detector, runs)

        monkeypatch.setattr(debug_infer, "warmup_detector", _spy)
        files = {"file": ("a.jpg", make_suitcase_image(), "image/jpeg")}
        first = client.post("/api/v1/debug/infer", files=files).json()["data"]
        second = client.post("/api/v1/debug/infer", files=files).json()["data"]

        assert len(calls) == 1  # 仅构造期预热一次；缓存命中不重复预热
        assert len(first["detector"]["warmup_ms"]) == 2  # 默认 2 次 dummy 推理，计入 meta
        assert second["detector"]["cache_hit"] is True

    def test_warmup_failure_does_not_block_inference(self, debug_client, monkeypatch):
        """预热抛异常：只告警不阻断，推理请求照常成功（与服务启动预热同一兑底策略）。"""
        client, _, _ = debug_client

        def _boom(detector, runs=2):
            raise RuntimeError("warmup failed")

        monkeypatch.setattr(debug_infer, "warmup_detector", _boom)
        files = {"file": ("a.jpg", make_suitcase_image(), "image/jpeg")}
        body = client.post("/api/v1/debug/infer", files=files).json()["data"]

        assert body["result"]["detections"]  # 推理照常出结果
        assert body["detector"]["warmup_ms"] == []  # 预热失败时 meta 为空列表

    def test_imgsz_override_effective_no_flag(self, debug_client):
        """覆盖生效（mock 后端 imgsz 取配置）时不标注：imgsz 回显 640 且无 ineffective 标记。"""
        client, _, _ = debug_client
        files = {"file": ("a.jpg", make_suitcase_image(), "image/jpeg")}
        body = client.post(
            "/api/v1/debug/infer", files=files, data={"imgsz": "640"}
        ).json()["data"]
        assert body["detector"]["imgsz"] == 640
        assert "imgsz_override_ineffective" not in body["detector"]

    def test_imgsz_override_ineffective_flag(self, monkeypatch):
        """imgsz 由权重事实决定（meta/静态形状优先）时如实标注覆盖未生效，不静默忽略。"""
        from app.utils.classes import load_class_catalog

        class _FixedImgszDetector(MockDetector):
            """模拟「imgsz 由权重事实决定」的后端：忽略配置值，固定 1280（同 meta.json 优先）。"""

            def __init__(self, catalog, settings):
                super().__init__(catalog, settings)
                self._imgsz = 1280

        monkeypatch.setattr(
            debug_infer, "create_detector", lambda s, c: _FixedImgszDetector(c, s)
        )
        catalog = load_class_catalog("configs/classes.yaml")
        cache = debug_infer.DebugDetectorCache(Settings(backend="mock"), catalog)
        payload = cache.infer(
            make_suitcase_image(), debug_infer.DetectorOverrides(imgsz=640)
        )
        assert payload["detector"]["imgsz"] == 1280  # 实际推理分辨率不受覆盖影响
        assert payload["detector"]["imgsz_override_ineffective"] is True  # 且如实标注

    def test_dataset_source(self, debug_client):
        """dataset_path 引用数据集图片：source 标记 kind=dataset，推理正常出框（第二种图片来源）。"""
        client, _, _ = debug_client
        body = client.post(
            "/api/v1/debug/infer", data={"dataset_path": "batch01_0001.jpg"}
        ).json()["data"]
        assert body["source"] == {"kind": "dataset", "name": "batch01_0001.jpg"}
        assert body["result"]["detections"]

    def test_missing_source(self, debug_client):
        """file 与 dataset_path 都不传 -> 400，message 引导上传图片（图片来源二选一的业务校验）。"""
        client, _, _ = debug_client
        res = client.post("/api/v1/debug/infer", data={"conf": "0.3"})
        assert res.status_code == 400
        assert "上传图片" in res.json()["message"]

    def test_conf_out_of_range(self, debug_client):
        """conf=1.5 超出 Form 字段声明的 0~0.99 -> 422：pydantic 范围校验先于推理执行。"""
        client, _, _ = debug_client
        res = client.post(
            "/api/v1/debug/infer",
            files={"file": ("a.jpg", make_suitcase_image(), "image/jpeg")},
            data={"conf": "1.5"},
        )
        assert res.status_code == 422


class TestTaskApi:
    """脚本任务接口的只读面与启动参数校验：列表/404 语义；非法 payload 一律 422，不拉起子进程。"""
    def test_empty_list(self, debug_client):
        """无任务时 GET /tasks 返回空数组（是合法空态，不是 404）。"""
        client, _, _ = debug_client
        assert client.get("/api/v1/debug/tasks").json()["data"] == []

    def test_task_not_found(self, debug_client):
        """不存在的任务：查询与停止都 404（任务未登记就没有可停的进程）。"""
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
        """启动参数校验矩阵：payload 为越界/越权组合，一律 422 且不拉起子进程。

        epochs=0/1000 越出 1~500、device=tpu 不在枚举模式、export 权重含 ..（防目录
        穿越校验）、kind=unknown 不在白名单——argv 由服务端拼装，非法参数挡在校验层。
        """
        client, _, _ = debug_client
        assert client.post("/api/v1/debug/tasks", json=payload).status_code == 422


def _cmd_print(req, python_executable=None):
    """command_builder 注入替身：跑一段打印两行 hello 的小 python，验证成功路径与日志落盘。"""
    return [sys.executable, "-u", "-c", "print('hello-1'); print('hello-2')"]


def _cmd_sleep(req, python_executable=None):
    """command_builder 注入替身：打印 start 后 sleep 60s，提供稳定运行中的子进程供停止/限流测试。"""
    return [sys.executable, "-u", "-c", "import time; print('start', flush=True); time.sleep(60)"]


class TestJobManager:
    """DebugJobManager 生命周期（绕过 HTTP 层直接实例化）：注入 command_builder 换成 tiny python 片段，
    验证启动/日志 cursor/停止进程树/并发上限——不真跑训练脚本（会拖进 ultralytics 与数据集依赖）。"""
    def test_success_and_log_cursor(self, tmp_path):
        """成功路径：轮询到 SUCCEEDED、exit_code=0、日志含 hello-1、.log 落盘且 log_file 指向它；
        cursor=next_cursor 复拉为空——增量语义：取过的行不重复返回。"""
        settings = Settings(debug_job_dir=str(tmp_path / "jobs"), debug_max_running_jobs=1)
        # command_builder 注入：start() 不再拼 scripts/train.py，改为执行 _cmd_print 的小片段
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
            # 不存在的任务取日志 -> 404（ApiError）
            from app.errors import ApiError

            with pytest.raises(ApiError):
                manager.log_file("dbg-missing")

            # cursor 语义：取过的不再重复返回
            later = manager.get(job.job_id).to_dict(cursor=data["next_cursor"])
            assert later["lines"] == []
        finally:
            manager.shutdown()

    def test_stop_kills_process(self, tmp_path):
        """停止运行中的任务：等子进程真正打印 start 再 stop（避免命中「进程尚未登记」的竞态分支），
        任务置 CANCELLED 且 finished_at 回填——验证 stop 作用于活进程的路径。"""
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
        """并发上限 1：首个任务占住额度后第二个 start -> 429；最后 stop 掉首个任务，避免子进程泄漏。"""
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
