"""FastAPI 应用入口。

启动：uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.detect import router as detect_router
from app.config import Settings
from app.errors import ApiError
from app.services import detector as detector_service
from app.services.batch import BatchJobManager
from app.utils.classes import load_class_catalog
from app.utils.image import new_request_id

logger = logging.getLogger("suitcase")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    _setup_logging(settings.log_level)

    catalog = load_class_catalog(settings.classes_file)
    detector = detector_service.create_detector(settings, catalog)

    app = FastAPI(
        title="行李箱部件识别服务",
        description="基于纯 RGB 图像的行李箱部件检测推理服务（目标检测后端：YOLO26）",
        version="1.0.0",
    )
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.detector = detector
    # 全局推理信号量：限制同时推理的图片数，防并发大图解码/推理造成内存/显存峰值
    # （设计文档 V1.2 7.4，GPU 建议 1~2，可用 SUITCASE_INFERENCE_CONCURRENCY 配置）
    app.state.inference_limiter = asyncio.Semaphore(settings.inference_concurrency)
    app.state.batch_manager = BatchJobManager(
        runner=lambda filename, data: detector_service.run_inference(detector, data),
        settings=settings,
        limiter=app.state.inference_limiter,
    )

    app.include_router(detect_router)

    # ---- 请求追踪：request_id 生成/透传（设计文档 7.1 字段约定）----
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or new_request_id()
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    # ---- 统一错误结构：{code, message, data}（设计文档 7.1）----
    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message, "data": None},
            headers={"X-Request-ID": getattr(request.state, "request_id", "")},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "code": 422,
                "message": f"请求参数校验失败: {exc.errors()[:3]}",
                "data": None,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("未处理异常 request_id=%s", getattr(request.state, "request_id", ""))
        return JSONResponse(
            status_code=500,
            content={"code": 500, "message": "服务内部错误，请联系管理员", "data": None},
        )

    return app


app = create_app()
