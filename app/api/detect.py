"""推理服务接口（设计文档 7.1 核心接口，V1.3 传输方式约定）。

- 单图接口 ``POST /api/v1/detect``：支持二进制文件流（multipart/form-data）
  或 Base64（application/json）两种上传方式；
- 路径识别接口 ``POST /api/v1/detect/path``：接收服务端可访问的图片路径 / URL
  （JSON），同步返回识别结果，不传图片文件；引用拉取与安全策略复用它同一套
  fetcher（http(s) 走 SSRF 校验，本地路径须在 SUITCASE_BATCH_LOCAL_DIR 白名单内）；
- 批量接口 ``POST /api/v1/detect/batch``：仅接收图片的对象存储 URL / 内网
  共享路径列表（JSON），不接收文件直传（V1.3 7.1：避免 100 张 × 20 MB
  直传打崩网关与内存）；请求体大小受应用层兜底限制（默认 50 MB）。

由于单图/批量接口需要按 Content-Type 手动分发与前置校验请求体大小，
requestBody 采用 openapi_extra 描述（Swagger 文档仍可用）。
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import time

from fastapi import APIRouter, Query, Request
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from app import errors
from app.api.response import ok
from app.schemas.detection import (
    BatchJobData,
    BatchSubmitData,
    BatchSubmitRequest,
    DetectBase64Request,
    DetectData,
    DetectPathRequest,
    HealthData,
    ModelInfoData,
)
from app.services.batch import BatchJobManager, check_batch_limit
from app.services.fetcher import fetch_image
from app.services.pipeline import run_inference

router = APIRouter(prefix="/api/v1")

# 进程启动时刻（Unix 秒）：/health 的 uptime_seconds 以此为基准
_STARTED_AT = time.time()

# 单图接口 openapi_extra 的 requestBody 描述：multipart 与 JSON Base64 两种上传方式
_DETECT_REQUEST_BODY = {
    "required": True,
    "content": {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "properties": {"file": {"type": "string", "format": "binary"}},
                "required": ["file"],
            }
        },
        "application/json": {
            "schema": {
                "type": "object",
                "properties": {
                    "image_base64": {
                        "type": "string",
                        "description": "图片内容的 base64 编码（不含 data: 前缀）",
                    },
                    "filename": {
                        "type": "string",
                        "description": "可选文件名，仅用于日志与错误提示",
                    },
                },
                "required": ["image_base64"],
            }
        },
    },
}

# 批量接口 openapi_extra 的 requestBody 描述：仅 JSON 图片引用列表（不接收文件直传）
_BATCH_REQUEST_BODY = {
    "required": True,
    "content": {
        "application/json": {
            "schema": {
                "type": "object",
                "properties": {
                    "images": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "图片引用列表（单次 ≤ 100 张）：对象存储 URL（http/https）"
                            "或 SUITCASE_BATCH_LOCAL_DIR 白名单内的内网共享路径；"
                            "不接收文件直传"
                        ),
                    }
                },
                "required": ["images"],
            }
        }
    },
}


def _get_detector(request: Request):
    """取主检测器实例（create_app 启动时装配到 app.state.detector）。"""
    return request.app.state.detector


def _get_batch_manager(request: Request) -> BatchJobManager:
    """取批量任务管理器实例（app.state.batch_manager）。"""
    return request.app.state.batch_manager


async def _read_upload(file: UploadFile, settings) -> bytes:
    """读取 multipart 上传文件：空文件 400，超过 settings.max_upload_bytes 413，成功返回图片字节。"""
    # 有界读取：最多读 max+1 字节。multipart 已由 Starlette 落临时盘，这里不
    # 再把超大文件一次性读进内存（无 Content-Length 的 chunked 请求同样受益）
    data = await file.read(settings.max_upload_bytes + 1)
    if not data:
        raise errors.bad_request(f"上传文件为空: {file.filename}")
    if len(data) > settings.max_upload_bytes:
        raise errors.file_too_large(
            f"图片 {file.filename} 大小超过上限 {settings.max_upload_mb:.1f} MB"
        )
    return data


def _content_length_guard(header: str | None, limit: int, message: str) -> None:
    """请求体 Content-Length 预检：超大请求在读入内存/临时盘之前拒绝（413）。

    与批量接口同一思路（V1.3 7.2：网关第一道防线，应用层兜底）：
    无 Content-Length（chunked）或非法值时交由读完后的精确校验兜底。
    """
    if not header:
        return
    try:
        length = int(header)
    except ValueError:
        return
    if length > limit:
        raise errors.file_too_large(message)


async def _read_body_limited(request: Request, limit: int, message: str) -> bytes:
    """有界读取请求体：没有 Content-Length（chunked）时也保证内存不超过 limit。"""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise errors.file_too_large(message)
        chunks.append(chunk)
    return b"".join(chunks)


async def _read_image_body(request: Request, settings) -> bytes:
    """按 Content-Type 分发读取单图：multipart 文件流或 JSON Base64（V1.3 7.1）。

    读取前先做 Content-Length 预检，超大请求体不应读完后才拒绝；无 Content-Length
    的 chunked 请求再由有界读取兜底（预检阈值留足余量，精确上限由后续校验把握）。
    """
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("application/json"):
        # base64 膨胀约 4/3，另留 JSON 包装余量
        limit = int(settings.max_upload_bytes * 4 / 3) + 65_536
        message = f"请求体超过大小上限（单图 {settings.max_upload_mb:.0f} MB，base64 计）"
        _content_length_guard(request.headers.get("content-length"), limit, message)
        body = await _read_body_limited(request, limit, message)
        try:
            payload = DetectBase64Request.model_validate_json(body)
            image_bytes = base64.b64decode(payload.image_base64, validate=True)
        except ValidationError as exc:
            raise errors.invalid_request(f"请求体校验失败: {exc.errors()[:3]}") from exc
        except (binascii.Error, ValueError) as exc:
            raise errors.decode_failed(f"image_base64 不是合法的 base64: {exc}") from exc
        if not image_bytes:
            raise errors.bad_request("image_base64 解码后为空")
        if len(image_bytes) > settings.max_upload_bytes:
            raise errors.file_too_large(
                f"图片 {payload.filename or 'base64'} 大小 "
                f"{len(image_bytes) / 1024 / 1024:.2f} MB "
                f"超过上限 {settings.max_upload_mb:.1f} MB"
            )
        return image_bytes

    _content_length_guard(
        request.headers.get("content-length"),
        settings.max_upload_bytes + 2 * 1024 * 1024,
        f"请求体超过大小上限（单图 {settings.max_upload_mb:.0f} MB，含表单开销）",
    )
    # multipart 分支强制要求合法 Content-Length 且拒绝 chunked 传输：Starlette
    # 的表单解析器对文件分片落盘没有大小上限（max_part_size 只约束普通字段，
    # 文件写入 SpooledTemporaryFile 不设限），chunked 请求体会先整体写入临时盘
    # 才轮到 _read_upload 的有界读取拒绝——磁盘写入已经发生。JSON/批量分支
    # 走 _read_body_limited 的逐块累计无此问题。HTTP/1.1 下 h11 按 CL 截断
    # 请求体，谨报小 CL 只会让表单解析失败（422），无法绕过上限；同时携带
    # Transfer-Encoding 与 CL 时按 chunked 处理，故 transfer-encoding 一律拒绝
    raw_length = request.headers.get("content-length")
    try:
        int(raw_length or "")
    except ValueError:
        raw_length = None
    if raw_length is None or request.headers.get("transfer-encoding"):
        raise errors.bad_request(
            "multipart 上传必须携带合法的 Content-Length（不支持 chunked 传输）"
        )
    form = await request.form()
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        raise errors.invalid_request(
            "缺少必需的 file 字段（multipart/form-data）或 image_base64 字段（application/json）"
        )
    return await _read_upload(upload, settings)


@router.post(
    "/detect",
    summary="单图识别：multipart 文件流或 JSON Base64 上传，同步返回识别结果",
    openapi_extra={"requestBody": _DETECT_REQUEST_BODY},
)
async def detect(
    request: Request,
    visualize: bool = Query(False, description="是否返回检测标注图（base64 PNG）"),
):
    """单图识别：按 Content-Type 读取图片 → 全局信号量限流 → 线程池推理 → 输出过模型校验。

    错误码语义集中在读取与推理链路：400 空文件/缺字段、413 大小超限、
    415 非 JPEG/PNG、422 请求体/base64/解码失败（见 _read_image_body 与
    run_inference 的输入校验）。
    """
    settings = request.app.state.settings
    detector = _get_detector(request)
    image_bytes = await _read_image_body(request, settings)

    # 推理为 CPU/GPU 密集型同步代码，放线程池避免阻塞事件循环；
    # 全局信号量限制同时推理的图片数（设计文档 V1.2 7.4）
    async with request.app.state.inference_limiter:
        data = await asyncio.to_thread(
            run_inference,
            detector,
            image_bytes,
            request_id=getattr(request.state, "request_id", None),
            visualize=visualize,
        )
    DetectData.model_validate(data)  # 输出前过一遍模型校验
    return ok(data)


@router.post(
    "/detect/path",
    summary="单图路径识别：接收图片路径 / URL（JSON），同步返回识别结果",
)
async def detect_by_path(
    request: Request,
    payload: DetectPathRequest,
    visualize: bool = Query(False, description="是否返回检测标注图（base64 PNG）"),
):
    """单图路径识别：按图片引用拉取字节 → 全局信号量限流 → 线程池推理 → 输出过模型校验。

    图片引用复用批量接口的拉取与安全策略（app/services/fetcher.py）：http(s) URL
    走 SSRF 校验；本地路径须位于 SUITCASE_BATCH_LOCAL_DIR 白名单内（未配置时拒绝
    本地路径）。错误码：400 引用为空/白名单外/文件不存在/下载失败、413 超过大小
    上限、415 非 JPEG/PNG、422 图片解码失败。
    """
    settings = request.app.state.settings
    detector = _get_detector(request)
    _, image_bytes = await asyncio.to_thread(fetch_image, payload.image_path, settings)

    # 推理为 CPU/GPU 密集型同步代码，放线程池避免阻塞事件循环；
    # 全局信号量限制同时推理的图片数（设计文档 V1.2 7.4）
    async with request.app.state.inference_limiter:
        data = await asyncio.to_thread(
            run_inference,
            detector,
            image_bytes,
            request_id=getattr(request.state, "request_id", None),
            visualize=visualize,
        )
    DetectData.model_validate(data)  # 输出前过一遍模型校验
    return ok(data)


@router.post(
    "/detect/batch",
    status_code=202,
    summary=(
        "批量识别：提交图片 URL / 内网路径列表（单次 ≤ 100 张，不接收文件直传），"
        "异步处理，立即返回 job_id"
    ),
    openapi_extra={"requestBody": _BATCH_REQUEST_BODY},
)
async def detect_batch(request: Request):
    """批量识别提交（202 Accepted）：校验请求体大小与图片数量后建异步任务，立即返回 job_id。

    仅接收 URL / 内网路径引用，不接收文件直传（V1.3 7.1）。错误码：413 请求体超限、
    422 请求体校验失败、400 数量为 0 或超上限、429 并发任务已达上限；进度与结果
    凭 job_id 轮询 GET /detect/batch/{job_id}。
    """
    settings = request.app.state.settings

    # 请求体大小兜底校验（V1.3 7.2：网关为第一道防线，应用层再校验一次；
    # 先看 Content-Length 快速拒绝，再按有界流式读取兜底 chunked 请求）
    limit = settings.batch_max_request_bytes
    message = f"批量请求体超过上限 {settings.batch_max_request_mb:.0f} MB"
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > limit:
                raise errors.file_too_large(message)
        except ValueError:
            pass  # 非法 Content-Length 交给有界读取兜底
    body = await _read_body_limited(request, limit, message)

    try:
        payload = BatchSubmitRequest.model_validate_json(body)
    except ValidationError as exc:
        raise errors.invalid_request(f"请求体校验失败: {exc.errors()[:3]}") from exc
    refs = payload.images
    check_batch_limit(len(refs), settings)  # 数量快速校验，避免无谓建任务

    manager = _get_batch_manager(request)
    job_id = await manager.submit(
        refs, request_id=getattr(request.state, "request_id", None)
    )
    data = BatchSubmitData(
        job_id=job_id,
        status="PENDING",
        accepted=len(refs),
        poll_url=f"/api/v1/detect/batch/{job_id}",
    ).model_dump()
    return ok(data)


@router.get(
    "/detect/batch/{job_id}",
    summary="查询批量任务状态与结果（PARTIAL_SUCCESS 时 summary 含成功/失败计数与逐图错误码）",
)
def get_batch_job(request: Request, job_id: str):
    """查询批量任务状态与结果（PARTIAL_SUCCESS 时含逐图错误码）；任务不存在或已过期清理后 404。"""
    manager = _get_batch_manager(request)
    job = manager.get(job_id)
    if job is None:
        raise errors.not_found(f"批量任务不存在或已过期: {job_id}")
    data = job.to_dict()
    BatchJobData.model_validate(data)
    return ok(data)


@router.get("/health", summary="健康检查")
def health(request: Request):
    """健康检查：返回实际后端、模型版本与进程存活时长（uptime_seconds，秒）。"""
    detector = _get_detector(request)
    data = HealthData(
        backend=detector.backend,
        model_version=detector.model_version,
        uptime_seconds=round(time.time() - _STARTED_AT, 1),
    ).model_dump()
    return ok(data)


@router.get("/model/info", summary="模型版本、类别及运行配置")
def model_info(request: Request):
    """模型元信息：版本、后端、设备、推理分辨率、阈值与类别表；输出过 ModelInfoData 校验后返回。"""
    detector = _get_detector(request)
    info = detector.info()
    ModelInfoData.model_validate(info)
    return ok(info)
