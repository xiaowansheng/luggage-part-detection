"""批量识别异步任务管理（设计文档 7.1：提交返回 job_id，轮询获取进度与结果）。

任务状态机（设计文档 V1.3 7.4）：

    PENDING -> PROCESSING ┬-> SUCCESS          （全部图片处理成功）
                          ├-> PARTIAL_SUCCESS  （部分图片失败；已成功图片的结果保留，
                          │                     summary 区分成功/失败计数与逐图错误码）
                          └-> FAILED           （任务级失败：入队异常、服务重启等）

逐图失败（下载失败 400、超限 413、格式 415、解码 422 等）不把任务整体置为
FAILED——已成功图片的推理结果正常保留，任务进入 PARTIAL_SUCCESS，避免前序
推理算力作废；调用方凭逐图 error_code 仅重提失败子集，而非整批重跑。

批量接口仅接收图片 URL / 内网路径引用（设计文档 V1.3 7.1），由本模块的
Worker 流程异步拉取（app/services/fetcher.py）后解码推理。

任务状态落盘到 batch_state_dir（每张图片处理后写一次 JSON）：
- 服务重启后，未完成（PENDING/PROCESSING）的任务统一置为 FAILED，
  失败原因为「服务重启」，客户端凭 job_id 重提；
- 已结束任务保留 job_ttl_seconds（默认 24 小时）后自动清理；
- **单进程假设**：任务状态存于进程内存，``uvicorn --workers N`` 下提交与轮询
  命中不同 worker 会 404；多实例部署需先引入 Redis 等共享存储（设计文档 7.4
  的任务队列阶段），当前请保持单 worker 运行。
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
from app.services.fetcher import fetch_image

logger = logging.getLogger(__name__)

# 单图处理函数：filename, image_bytes -> DetectData 字典；失败抛 ApiError（code 即错误码）
ImageRunner = Callable[[str, bytes], dict]

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_SUCCESS = "SUCCESS"
STATUS_PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
STATUS_FAILED = "FAILED"
ACTIVE_STATUSES = (STATUS_PENDING, STATUS_PROCESSING)
FINISHED_STATUSES = (STATUS_SUCCESS, STATUS_PARTIAL_SUCCESS, STATUS_FAILED)

RESTART_ERROR = "服务重启"


def check_batch_limit(count: int, settings: Settings) -> None:
    """批量图片数上限校验（接口层与任务管理器共用同一实现与文案）。"""
    if count == 0:
        raise errors.bad_request("至少提交一张图片（URL / 路径引用）")
    if count > settings.batch_max_images:
        raise errors.bad_request(
            f"单次批量任务不超过 {settings.batch_max_images} 张，当前 {count} 张"
        )


@dataclass
class BatchJob:
    job_id: str
    accepted: int
    # 提交请求的 request_id（设计文档 7.4：job_id 与 request_id 关联留存供审计）
    request_id: str | None = None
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
            "request_id": self.request_id,
            "accepted": self.accepted,
            "progress": {
                "total": self.total,
                "processed": self.processed,
                "succeeded": self.succeeded,
                "failed": self.failed,
            },
            # 任务结束后的成功/失败汇总（设计文档 V1.3 7.4：summary 区分计数）
            "summary": (
                {"succeeded_count": self.succeeded, "failed_count": self.failed}
                if finished
                else None
            ),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "results": list(self.results) if finished else None,  # 快照：不与写入协程共享活引用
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

    async def submit(self, refs: list[str], request_id: str | None = None) -> str:
        """提交批量任务，返回 job_id。refs 为图片引用（URL / 白名单内路径）列表。"""
        check_batch_limit(len(refs), self._settings)
        for ref in refs:
            if not isinstance(ref, str) or not ref.strip():
                raise errors.bad_request("图片引用列表包含空值")
        async with self._lock:
            self._purge_expired_locked()
            if self._active_count() >= self._settings.batch_max_active_jobs:
                raise errors.too_many_requests(
                    f"并发批量任务已达上限 {self._settings.batch_max_active_jobs}，请稍后重试"
                )
            job_id = f"job-{secrets.token_hex(8)}"
            job = BatchJob(
                job_id=job_id, accepted=len(refs), total=len(refs), request_id=request_id
            )
            self._jobs[job_id] = job
            self._persist(job)

        task = asyncio.create_task(self._run(job, refs))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        logger.info(
            "批量任务已提交 job=%s images=%d request_id=%s",
            job_id, len(refs), request_id or "-",
        )
        return job_id

    async def _run_one(self, filename: str, image_bytes: bytes) -> dict:
        if self._limiter is not None:
            async with self._limiter:
                return await asyncio.to_thread(self._runner, filename, image_bytes)
        return await asyncio.to_thread(self._runner, filename, image_bytes)

    async def _persist_async(self, job: BatchJob) -> None:
        """落盘放线程池：协程内同步写盘会阻塞事件循环，拖慢同时段所有请求；
        每图全量重写的 IO 也在后台线程消化。"""
        await asyncio.to_thread(self._persist, job)

    async def _run(self, job: BatchJob, refs: list[str]) -> None:
        job.status = STATUS_PROCESSING
        job.updated_at = time.time()
        await self._persist_async(job)
        try:
            for ref in refs:
                result: dict
                try:
                    # 拉取（网络/磁盘 IO）与推理（CPU/GPU 密集）均为阻塞代码，
                    # 放线程池避免阻塞事件循环；推理受全局信号量约束（V1.2 7.4）
                    filename, image_bytes = await asyncio.to_thread(
                        fetch_image, ref, self._settings
                    )
                    data = await self._run_one(filename, image_bytes)
                    data.pop("visualization_base64", None)  # 批量结果不带可视化，控制响应体积
                    result = {"filename": ref, "status": "ok", **data}
                    job.succeeded += 1
                except errors.ApiError as exc:
                    # 逐图失败：独立错误码 + 可展示原因（V1.3 7.4），不整体置 FAILED
                    result = {
                        "filename": ref,
                        "status": "failed",
                        "error": exc.message,
                        "error_code": exc.code,
                    }
                    job.failed += 1
                    logger.warning(
                        "批量任务 job=%s request_id=%s 图片 %s 处理失败(%s): %s",
                        job.job_id, job.request_id or "-", ref, exc.code, exc.message,
                    )
                except Exception as exc:
                    message = str(exc) or exc.__class__.__name__
                    result = {
                        "filename": ref,
                        "status": "failed",
                        "error": message,
                        "error_code": 500,
                    }
                    job.failed += 1
                    logger.warning(
                        "批量任务 job=%s request_id=%s 图片 %s 处理失败: %s",
                        job.job_id, job.request_id or "-", ref, message,
                    )
                job.results.append(result)
                job.processed += 1
                job.updated_at = time.time()
                await self._persist_async(job)
        except Exception as exc:  # 任务级异常（如运行器本身崩溃）
            job.status = STATUS_FAILED
            job.error = str(exc) or exc.__class__.__name__
            job.updated_at = time.time()
            await self._persist_async(job)
            logger.exception("批量任务异常终止 job=%s", job.job_id)
            return
        # 部分成功语义（V1.3 7.4）：有失败图片时任务进入 PARTIAL_SUCCESS，
        # 已成功图片的推理结果保留，避免前序算力作废
        job.status = STATUS_SUCCESS if job.failed == 0 else STATUS_PARTIAL_SUCCESS
        job.updated_at = time.time()
        await self._persist_async(job)
        logger.info(
            "批量任务完成 job=%s request_id=%s status=%s ok=%d failed=%d",
            job.job_id, job.request_id or "-", job.status, job.succeeded, job.failed,
        )

    def get(self, job_id: str) -> BatchJob | None:
        return self._jobs.get(job_id)

    async def purge_expired(self) -> int:
        """清理过期任务（供 lifespan 周期调用），返回剩余任务数。

        此前清理只在新 submit 时触发：长期无提交时，过期任务（含重启恢复
        载入的）会一直滞留内存与 batch_state_dir。
        """
        async with self._lock:
            self._purge_expired_locked()
            return len(self._jobs)
