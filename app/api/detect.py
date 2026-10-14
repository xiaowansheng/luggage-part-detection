"""推理服务接口（设计文档 7.1 核心接口）。"""
from __future__ import annotations

import asyncio
import time

from fastapi import APIRouter, File, Query, Request, UploadFile

from app import errors
from app.schemas.detection import (
    BatchJobData,
    BatchSubmitData,
    DetectData,
    HealthData,
    ModelInfoData,
)
from app.services import detector as detector_service
from app.services.batch import BatchJobManager, check_batch_limit

router = APIRouter(prefix="/api/v1")

_STARTED_AT = time.time()


def _get_detector(request: Request):
    return request.app.state.detector


def _get_batch_manager(request: Request) -> BatchJobManager:
    return request.app.state.batch_manager


async def _read_upload(file: UploadFile, settings) -> bytes:
    data = await file.read()
    if not data:
        raise errors.bad_request(f"上传文件为空: {file.filename}")
    if len(data) > settings.max_upload_bytes:
        raise errors.file_too_large(
            f"图片 {file.filename} 大小 {len(data) / 1024 / 1024:.2f} MB "
            f"超过上限 {settings.max_upload_mb:.1f} MB"
        )
    return data


@router.post(
    "/detect",
    summary="单图识别：上传一张图片，同步返回识别结果",
)
async def detect(
    request: Request,
    file: UploadFile = File(..., description="JPEG / PNG 图片"),
    visualize: bool = Query(False, description="是否返回检测标注图（base64 PNG）"),
):
    settings = request.app.state.settings
    detector = _get_detector(request)
    image_bytes = await _read_upload(file, settings)

    # 推理为 CPU/GPU 密集型同步代码，放线程池避免阻塞事件循环；
    # 全局信号量限制同时推理的图片数（设计文档 V1.2 7.4）
    async with request.app.state.inference_limiter:
        data = await asyncio.to_thread(
            detector_service.run_inference,
            detector,
            image_bytes,
            request_id=getattr(request.state, "request_id", None),
            visualize=visualize,
        )
    DetectData.model_validate(data)  # 输出前过一遍模型校验
    return detector_service.ok(data)


@router.post(
    "/detect/batch",
    status_code=202,
    summary="批量识别：提交任务（单次 ≤ 100 张），异步处理，立即返回 job_id",
)
async def detect_batch(
    request: Request,
    files: list[UploadFile] = File(..., description="JPEG / PNG 图片列表"),
):
    settings = request.app.state.settings
    check_batch_limit(len(files), settings)  # 读文件前先快速校验数量，避免无谓读盘

    items: list[tuple[str, bytes]] = []
    for f in files:
        data = await _read_upload(f, settings)
        items.append((f.filename or "unnamed", data))

    manager = _get_batch_manager(request)
    job_id = await manager.submit(items)
    data = BatchSubmitData(
        job_id=job_id,
        status="PENDING",
        accepted=len(items),
        poll_url=f"/api/v1/detect/batch/{job_id}",
    ).model_dump()
    return detector_service.ok(data)


@router.get(
    "/detect/batch/{job_id}",
    summary="查询批量任务状态与结果",
)
def get_batch_job(request: Request, job_id: str):
    manager = _get_batch_manager(request)
    job = manager.get(job_id)
    if job is None:
        raise errors.not_found(f"批量任务不存在或已过期: {job_id}")
    data = job.to_dict()
    BatchJobData.model_validate(data)
    return detector_service.ok(data)


@router.get("/health", summary="健康检查")
def health(request: Request):
    detector = _get_detector(request)
    data = HealthData(
        backend=detector.backend,
        model_version=detector.model_version,
        uptime_seconds=round(time.time() - _STARTED_AT, 1),
    ).model_dump()
    return detector_service.ok(data)


@router.get("/model/info", summary="模型版本、类别及运行配置")
def model_info(request: Request):
    detector = _get_detector(request)
    info = detector.info()
    ModelInfoData.model_validate(info)
    return detector_service.ok(info)
