"""批量识别异步任务管理（设计文档 7.1：提交返回 job_id，轮询获取进度与结果）。

任务状态机（设计文档 V1.2 7.4）：

    PENDING -> PROCESSING -> SUCCESS
                    |
                    +--------> FAILED（记录失败原因与失败图片清单）

逐图失败不改变任务状态（记入 results 与 progress.failed）；仅当任务本身
异常终止才置 FAILED。

任务状态落盘到 batch_state_dir（每张图片处理后写一次 JSON）：
- 服务重启后，未完成（PENDING/PROCESSING）的任务统一置为 FAILED，
  失败原因为「服务重启」，客户端凭 job_id 重提；
- 已结束任务保留 job_ttl_seconds（默认 24 小时）后自动清理。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from app import errors
from app.config import Settings, resolve_path

logger = logging.getLogger(__name__)

# 单图处理函数：filename, image_bytes -> DetectData 字典；失败抛 ApiError
ImageRunner = Callable[[str, bytes], dict]

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_SUCCESS = "SUCCESS"
STATUS_FAILED = "FAILED"
ACTIVE_STATUSES = (STATUS_PENDING, STATUS_PROCESSING)
FINISHED_STATUSES = (STATUS_SUCCESS, STATUS_FAILED)

RESTART_ERROR = "服务重启"


def check_batch_limit(count: int, settings: Settings) -> None:
    """批量图片数上限校验（接口层与任务管理器共用同一实现与文案）。"""
    if count == 0:
        raise errors.bad_request("至少上传一张图片")
    if count > settings.batch_max_images:
        raise errors.bad_request(
            f"单次批量任务不超过 {settings.batch_max_images} 张，当前 {count} 张"
        )


@dataclass
class BatchJob:
    job_id: str
    accepted: int
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    status: str = STATUS_PENDING
    total: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    results: list[dict] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        finished = self.status in FINISHED_STATUSES
        return {
            "job_id": self.job_id,
            "status": self.status,
            "accepted": self.accepted,
            "progress": {
                "total": self.total,
                "processed": self.processed,
                "succeeded": self.succeeded,
                "failed": self.failed,
            },
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "results": self.results if finished else None,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BatchJob":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})


class BatchJobManager:
    def __init__(
        self,
        runner: ImageRunner,
        settings: Settings,
        limiter: asyncio.Semaphore | None = None,
    ):
        self._runner = runner
        self._settings = settings
        self._limiter = limiter  # 全局推理信号量（设计文档 V1.2 7.4）
        self._jobs: OrderedDict[str, BatchJob] = OrderedDict()
        self._tasks: set[asyncio.Task] = set()  # 持有引用，防止后台任务被 GC
        self._lock = asyncio.Lock()
        self._state_dir = resolve_path(settings.batch_state_dir)
        self._recover()

    # -- 状态落盘与恢复 ---------------------------------------------------

    def _job_path(self, job_id: str) -> Path:
        return self._state_dir / f"{job_id}.json"

    def _persist(self, job: BatchJob) -> None:
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True)
            path = self._job_path(job.job_id)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(asdict(job), ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except Exception as exc:
            logger.warning("批量任务状态落盘失败 job=%s: %s", job.job_id, exc)

    def _delete_state(self, job_id: str) -> None:
        try:
            self._job_path(job_id).unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("批量任务状态文件删除失败 job=%s: %s", job_id, exc)

    def _recover(self) -> None:
        """重启恢复：未完成任务统一置 FAILED（原因：服务重启），已结束任务按 TTL 清理。"""
        if not self._state_dir.exists():
            return
        now = time.time()
        interrupted = 0
        for path in sorted(self._state_dir.glob("*.json")):
            if path.suffix == ".tmp":
                continue
            try:
                job = BatchJob.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("批量任务状态文件损坏，已忽略 %s: %s", path.name, exc)
                path.unlink(missing_ok=True)
                continue
            if job.status in ACTIVE_STATUSES:
                job.status = STATUS_FAILED
                job.error = RESTART_ERROR
                job.updated_at = now
                interrupted += 1
                self._persist(job)
            if now - job.updated_at > self._settings.job_ttl_seconds:
                path.unlink(missing_ok=True)
                continue
            self._jobs[job.job_id] = job
        if interrupted:
            logger.warning("服务重启：%d 个未完成批量任务已置为 FAILED", interrupted)

    def _purge_expired_locked(self) -> None:
        now = time.time()
        ttl = self._settings.job_ttl_seconds
        for jid, job in list(self._jobs.items()):
            if job.status in FINISHED_STATUSES and now - job.updated_at > ttl:
                del self._jobs[jid]
                self._delete_state(jid)

    # -- 内部工具 ---------------------------------------------------------

    def _active_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status in ACTIVE_STATUSES)

    # -- 对外接口 ---------------------------------------------------------

    async def submit(self, items: list[tuple[str, bytes]]) -> str:
        """提交批量任务，返回 job_id。items 为 (filename, image_bytes) 列表。"""
        check_batch_limit(len(items), self._settings)
        async with self._lock:
            self._purge_expired_locked()
            if self._active_count() >= self._settings.batch_max_active_jobs:
                raise errors.too_many_requests(
                    f"并发批量任务已达上限 {self._settings.batch_max_active_jobs}，请稍后重试"
                )
            job_id = f"job-{secrets.token_hex(8)}"
            job = BatchJob(job_id=job_id, accepted=len(items), total=len(items))
            self._jobs[job_id] = job
            self._persist(job)

        task = asyncio.create_task(self._run(job, items))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        logger.info("批量任务已提交 job=%s images=%d", job_id, len(items))
        return job_id

    async def _run_one(self, filename: str, image_bytes: bytes) -> dict:
        if self._limiter is not None:
            async with self._limiter:
                return await asyncio.to_thread(self._runner, filename, image_bytes)
        return await asyncio.to_thread(self._runner, filename, image_bytes)

    async def _run(self, job: BatchJob, items: list[tuple[str, bytes]]) -> None:
        job.status = STATUS_PROCESSING
        job.updated_at = time.time()
        self._persist(job)
        try:
            for filename, image_bytes in items:
                result: dict
                try:
                    # 推理是 CPU/GPU 密集型同步代码，放线程池避免阻塞事件循环
                    data = await self._run_one(filename, image_bytes)
                    data.pop("visualization_base64", None)  # 批量结果不带可视化，控制响应体积
                    result = {"filename": filename, "status": "ok", **data}
                    job.succeeded += 1
                except Exception as exc:
                    message = str(exc) or exc.__class__.__name__
                    result = {"filename": filename, "status": "failed", "error": message}
                    job.failed += 1
                    logger.warning("批量任务 job=%s 图片 %s 处理失败: %s", job.job_id, filename, message)
                job.results.append(result)
                job.processed += 1
                job.updated_at = time.time()
                self._persist(job)
        except Exception as exc:  # 任务级异常（如运行器本身崩溃）
            job.status = STATUS_FAILED
            job.error = str(exc) or exc.__class__.__name__
            job.updated_at = time.time()
            self._persist(job)
            logger.exception("批量任务异常终止 job=%s", job.job_id)
            return
        job.status = STATUS_SUCCESS
        job.updated_at = time.time()
        self._persist(job)
        logger.info(
            "批量任务完成 job=%s ok=%d failed=%d", job.job_id, job.succeeded, job.failed
        )

    def get(self, job_id: str) -> BatchJob | None:
        return self._jobs.get(job_id)
