"""FastAPI 应用入口。

启动：uvicorn app.main:app --host 127.0.0.1 --port 8000
（确需局域网访问才绑 0.0.0.0；调试台另有仅本机访问限制）
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.debug import page_router as debug_page_router
from app.api.debug import router as debug_router
from app.api.detect import router as detect_router
from app.api.labels import router as labels_router
from app.config import Settings
from app.errors import ApiError
from app.services.batch import BatchJobManager
from app.services.debug_infer import DebugDetectorCache
from app.services.debug_jobs import DebugJobManager
from app.services.detector import create_detector
from app.services.pipeline import run_inference, warmup_detector
from app.utils.classes import load_class_catalog
from app.utils.image import new_request_id
from app.utils.label_categories import label_catalog_from_classes

logger = logging.getLogger("suitcase")  # 应用统一日志命名空间（输出格式由 _setup_logging 配置在根 logger 上）


def _setup_logging(level: str) -> None:
    """初始化根日志：级别取配置 log_level（非法值回退 INFO），格式统一为「时间 级别 [模块名] 消息」。"""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


async def _batch_purge_loop(app_: FastAPI) -> None:
    """后台周期任务：每小时清理一次过期的已结束批量任务。"""
    while True:
        await asyncio.sleep(3600.0)
        manager: BatchJobManager | None = getattr(app_.state, "batch_manager", None)
        if manager is None:
            continue
        try:
            await manager.purge_expired()
        except Exception:
            logger.warning("批量任务过期清理失败", exc_info=True)


def create_app(settings: Settings | None = None) -> FastAPI:
    """装配应用：检测器与类别目录（含标签分类视图）、批量任务管理器、调试台、请求追踪中间件与三个异常处理器。

    settings 缺省时从环境变量/.env 构建；启动期加载类别目录/模型权重失败会直接抛错
    （fail fast）。调试台路由按 settings.debug_page_enabled 决定是否注册。
    """
    settings = settings or Settings()
    _setup_logging(settings.log_level)

    catalog = load_class_catalog(settings.classes_file)
    # 标签分类已并入统一类别表（V1.7）：由同一 catalog 派生只读视图供查询接口使用
    label_catalog = label_catalog_from_classes(catalog)
    detector = create_detector(settings, catalog)

    @asynccontextmanager
    async def lifespan(app_: FastAPI):
        """启动/关闭生命周期：启动时预热推理并挂起批量任务清理循环；关闭时取消循环并结束调试台拉起的子进程。"""
        # 启动期推理预热：首个真实请求不再承担 ORT/torch 首跑的初始化成本。
        # uvicorn 生命周期结束前不受理请求，同步阻塞在此换取首请求零预热开销；
        # 多 worker 部署时每个 worker 各自预热一次。失败只告警不阻断启动。
        if settings.warmup_enabled:
            try:
                durations = warmup_detector(detector)
                logger.info(
                    "推理预热完成（%d 次 dummy 推理，%s ms，首次/稳态）",
                    len(durations),
                    "/".join(f"{d:.0f}" for d in durations),
                )
            except Exception:
                logger.warning("推理预热失败，服务照常启动（首个请求会略慢）", exc_info=True)
        # 周期清理过期批量任务（默认每小时一次）：不再依赖新请求触发，
        # 长期无提交时过期任务也能正常回收
        purge_task = asyncio.create_task(_batch_purge_loop(app_))
        try:
            yield
        finally:
            # 放在 finally：启动/运行期异常也照常回收资源
            purge_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await purge_task
            # 关闭时结束调试台拉起的训练/评估子进程，避免残留进程继续占显存
            jobs: DebugJobManager | None = getattr(app_.state, "debug_jobs", None)
            if jobs is not None:
                jobs.shutdown()

    app = FastAPI(
        title="行李箱部件识别服务",
        description="基于纯 RGB 图像的行李箱部件检测推理服务（目标检测后端：YOLO26）",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.catalog = catalog
    app.state.label_catalog = label_catalog
    app.state.detector = detector
    # 全局推理信号量：限制同时推理的图片数，防并发大图解码/推理造成内存/显存峰值
    # （设计文档 V1.2 7.4，GPU 建议 1~2，可用 SUITCASE_INFERENCE_CONCURRENCY 配置）
    app.state.inference_limiter = asyncio.Semaphore(settings.inference_concurrency)
    app.state.batch_manager = BatchJobManager(
        runner=lambda filename, data: run_inference(detector, data),
        settings=settings,
        limiter=app.state.inference_limiter,
    )

    app.include_router(detect_router)
    app.include_router(labels_router)

    if settings.debug_page_enabled:
        app.include_router(debug_router)
        app.include_router(debug_page_router)
        # 调试推理用独立检测器缓存，参数覆盖不会串到 app.state.detector 上
        app.state.debug_infer = DebugDetectorCache(settings, catalog)
        app.state.debug_jobs = DebugJobManager(settings)
        logger.warning(
            "调试台已启用: GET /debug（本机默认 http://127.0.0.1:8000/debug）——可用任意阈值试跑推理、"
            "触发训练脚本；生产环境请设 SUITCASE_DEBUG_PAGE_ENABLED=false"
        )
    else:
        app.state.debug_infer = None
        app.state.debug_jobs = None

    # ---- 请求追踪：request_id 生成/透传（设计文档 7.1 字段约定）----
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        """请求追踪（设计文档 7.1）：透传调用方 X-Request-ID，缺省生成新 id，响应头原样回传。"""
        request_id = request.headers.get("X-Request-ID") or new_request_id()
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    # ---- 统一错误结构：{code, message, data}（设计文档 7.1）----
    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError):
        """业务异常（ApiError）→ 统一错误体 {code, message, data}（设计文档 7.1），HTTP 状态码取自异常。"""
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message, "data": None},
            headers={"X-Request-ID": getattr(request.state, "request_id", "")},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """FastAPI 参数校验失败 → 422 统一错误体；message 只带前 3 条错误，避免响应过长。"""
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
        """兕底异常处理器：记完整堆栈日志后返回 500 通用文案，不向客户端泄露内部细节。"""
        logger.exception("未处理异常 request_id=%s", getattr(request.state, "request_id", ""))
        return JSONResponse(
            status_code=500,
            content={"code": 500, "message": "服务内部错误，请联系管理员", "data": None},
        )

    return app


app = create_app()
