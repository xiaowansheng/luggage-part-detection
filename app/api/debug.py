"""调试台接口（本地开发工具，非对外业务契约）。

页面入口 ``GET /debug``，数据接口集中在 ``/api/v1/debug/*``：

| 接口 | 用途 |
| --- | --- |
| ``GET  /env`` | 依赖版本、GPU、数据集/模型清单、训练配置与服务配置快照 |
| ``GET  /dataset/images`` | 分页列数据集图片（带标注行数，便于挑样本） |
| ``GET  /dataset/image`` | 按相对路径返回数据集图片（供页面预览，越界拒绝） |
| ``GET  /dataset/label`` | 返回该图的 YOLO 标注框（页面用虚线叠加 GT 对比） |
| ``POST /infer`` | 带 conf/iou/imgsz/两阶段/关联 覆盖的调试推理 |
| ``POST /detectors/reload`` | 清空调试检测器缓存，重新发现 models/ 下的新权重 |
| ``GET  /tasks`` / ``POST /tasks`` | 脚本任务（训练/评估/导出）列表与启动 |
| ``GET  /tasks/{id}`` | 任务状态 + 按 cursor 增量拉取日志 |
| ``POST /tasks/{id}/stop`` | 结束任务（整棵进程树） |
| ``GET  /tasks/{id}/log`` | 下载完整日志文本 |

整体受 ``SUITCASE_DEBUG_PAGE_ENABLED`` 控制：关闭时这些路由不会被注册。
"""
from __future__ import annotations

import asyncio
import ipaddress
import mimetypes
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from app import errors
from app.api.response import ok
from app.config import ROOT
from app.schemas.debug import DebugTaskRequest
from app.services import debug_env
from app.services.debug_infer import DetectorOverrides, resolve_weights


def _is_local_host(host: str) -> bool:
    """判断来源是否为本机：兼容 IPv6 全写、IPv4-mapped 与 TestClient 伪主机。"""
    if host in ("", "localhost", "testclient"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_loopback


def _local_only(request: Request) -> None:
    """调试台仅允许本机访问（非回环客户端一律 403）。

    调试台能读数据集、拉起训练脚本，比业务接口敏感得多；生产设
    SUITCASE_DEBUG_PAGE_ENABLED=false 是第一道防线，这里是第二道：
    忘记关闭时服务即使绑到 0.0.0.0，远程也无法访问调试接口。
    反向代理场景下 client.host 是代理地址（常为 127.0.0.1），此时再检查
    X-Forwarded-For：出现非回环跳即拒绝。该头只用于「额外拒绝」，不用于
    放行——直连远程伪造它仍会被 client.host 判定拦下；代理未透传该头时
    无法区分，生产环境请务必关闭调试台。确需远程使用设
    SUITCASE_DEBUG_ALLOW_REMOTE=true。
    """
    settings = request.app.state.settings
    if settings.debug_allow_remote:
        return
    host = request.client.host if request.client else ""
    if not _is_local_host(host):
        raise errors.forbidden(
            f"调试台仅允许本机访问（客户端 {host}）；确需远程使用请设 "
            "SUITCASE_DEBUG_ALLOW_REMOTE=true"
        )
    forwarded = [
        part.strip()
        for part in request.headers.get("x-forwarded-for", "").split(",")
        if part.strip()
    ]
    remote = [h for h in forwarded if not _is_local_host(h)]
    if remote:
        raise errors.forbidden(
            f"调试台仅允许本机访问（X-Forwarded-For 含远程客户端 {remote[0]}）；"
            "确需远程使用请设 SUITCASE_DEBUG_ALLOW_REMOTE=true"
        )


router = APIRouter(
    prefix="/api/v1/debug", tags=["debug"], dependencies=[Depends(_local_only)]
)

# 调试页本身（不进 OpenAPI 文档，避免和业务接口混在一起）
page_router = APIRouter(
    include_in_schema=False, dependencies=[Depends(_local_only)]
)

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"  # 调试页所在目录（app/static）


@page_router.get("/debug")
def debug_page():
    """单文件调试台（无构建步骤、无外部 CDN，离线可用）。"""
    path = _STATIC_DIR / "debug.html"
    if not path.exists():
        raise errors.not_found("调试页文件缺失: app/static/debug.html")
    # 每次读盘：改页面后刷新即生效，不用重启服务
    return HTMLResponse(
        path.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"}
    )


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _cache(request: Request):
    """取调试检测器缓存（DebugDetectorCache）；调试台未启用时 404。"""
    cache = getattr(request.app.state, "debug_infer", None)
    if cache is None:
        raise errors.not_found("调试台未启用（SUITCASE_DEBUG_PAGE_ENABLED=false）")
    return cache


def _jobs(request: Request):
    """取脚本任务管理器（DebugJobManager）；调试台未启用时 404。"""
    manager = getattr(request.app.state, "debug_jobs", None)
    if manager is None:
        raise errors.not_found("调试台未启用（SUITCASE_DEBUG_PAGE_ENABLED=false）")
    return manager


def _safe_image_path(request: Request, rel: str) -> Path:
    """把页面传来的相对路径解析为 datasets 下的真实文件，越界一律拒绝。

    目录穿越是本模块唯一的文件读取入口，这里不接受绝对路径、``..`` 与非法后缀，
    解析后再用 is_relative_to 复核一次（防符号链接逃逸）。
    """
    settings = request.app.state.settings
    images_dir, _ = debug_env.dataset_dirs(settings)
    raw = (rel or "").strip()
    if not raw or "\x00" in raw:
        raise errors.invalid_request("path 不能为空")
    candidate = Path(raw)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise errors.invalid_request("path 需为 datasets 图片目录下的相对路径")
    if candidate.suffix.lower() not in debug_env.IMG_EXTS:
        raise errors.unsupported_format(f"不支持的图片后缀: {candidate.suffix}")
    root = images_dir.resolve()
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise errors.not_found(f"数据集图片不存在: {rel}")
    return resolved


def _label_path(request: Request, rel: str) -> Path:
    """由图片相对路径推 YOLO 标注文件路径：labels 目录下同名 .txt（保留 split 子目录结构）。"""
    settings = request.app.state.settings
    _, labels_dir = debug_env.dataset_dirs(settings)
    return labels_dir / Path(rel).with_suffix(".txt")


def _parse_label(path: Path) -> dict:
    """解析 YOLO TXT：``class_id cx cy w h``（归一化中心点与宽高）。"""
    boxes: list[dict] = []
    invalid: list[dict] = []
    if not path.exists():
        return {"exists": False, "boxes": boxes, "invalid": invalid}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"exists": True, "error": str(exc), "boxes": boxes, "invalid": invalid}

    for lineno, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            invalid.append({"line": lineno, "raw": line})
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            invalid.append({"line": lineno, "raw": line})
            continue
        boxes.append(
            {"class_id": class_id, "cx": cx, "cy": cy, "w": w, "h": h, "line": lineno}
        )
    return {"exists": True, "boxes": boxes, "invalid": invalid}


# ---------------------------------------------------------------------------
# 环境 / 数据集
# ---------------------------------------------------------------------------

@router.get("/env", summary="依赖版本、GPU、数据集、模型与配置快照")
async def env(request: Request):
    """环境快照：依赖版本、GPU、数据集/模型清单、难例库与训练/服务配置（debug_env.probe）。

    probe 放线程池执行（首次探测要 import torch，耗时数秒）；返回前用运行中的
    检测器覆盖 server 段的 backend/model_version/device/imgsz/model_file——
    配置 auto 时真实后端以服务实例为准。
    """
    settings = request.app.state.settings
    catalog = request.app.state.catalog
    detector = request.app.state.detector
    # 首次探测要 import torch，放线程池避免卡住事件循环
    data = await asyncio.to_thread(debug_env.probe, settings, catalog)
    # 以正在服务的检测器为准（配置 auto 时真实后端可能是 mock/onnx），
    # 页面顶部与 mock 警告条都依赖这一项，不能只回显配置值
    weights = resolve_weights(settings)
    data["server"].update(
        {
            "backend": detector.backend,
            "model_version": detector.model_version,
            "device": detector.device_name,
            "imgsz": detector.imgsz,
            "model_file": (
                weights.resolve().relative_to(ROOT).as_posix() if weights else None
            ),
        }
    )
    return ok(data)


@router.get("/dataset/images", summary="分页列数据集图片")
def dataset_images(
    request: Request,
    split: str = Query("", description="train / val / test；空 = 扁平原始目录"),
    q: str = Query("", description="文件名过滤"),
    limit: int = Query(60, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """分页列数据集图片（带标注行数，便于挑样本）。

    split 非法时 422；split 为空时列扁平原始目录，该目录为空但已划分时退化
    汇总各 split（见 debug_env.list_images）。
    """
    settings = request.app.state.settings
    if split and split not in debug_env.SPLITS:
        raise errors.invalid_request(f"split 只能是 {list(debug_env.SPLITS)} 或空")
    return ok(debug_env.list_images(settings, split=split, query=q, limit=limit, offset=offset))


@router.get("/dataset/image", summary="按相对路径返回数据集图片")
def dataset_image(request: Request, path: str = Query(..., description="相对 images 根的路径")):
    """返回数据集图片二进制（media type 按扩展名推断）；路径校验见 _safe_image_path（422/415/404）。"""
    file = _safe_image_path(request, path)
    media_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    return FileResponse(file, media_type=media_type, headers={"Cache-Control": "no-store"})


@router.get("/dataset/label", summary="返回该图的 YOLO 标注框（GT）")
def dataset_label(request: Request, path: str = Query(...)):
    """返回该图的 YOLO GT 标注框（归一化 cx/cy/w/h）；标注文件缺失时 exists=false，页面不叠加虚线。"""
    image = _safe_image_path(request, path)
    label = _label_path(request, path)
    data = _parse_label(label)
    data["image"] = image.name
    data["label_file"] = label.name
    return ok(data)


# ---------------------------------------------------------------------------
# 调试推理
# ---------------------------------------------------------------------------

@router.post("/infer", summary="带参数覆盖的调试推理（不写难例库，独立于服务主检测器）")
async def debug_infer(
    request: Request,
    file: UploadFile | None = File(default=None, description="上传图片"),
    dataset_path: str | None = Form(default=None, description="或选数据集图片（相对路径）"),
    conf: float | None = Form(default=None, ge=0.0, le=0.99),
    iou: float | None = Form(default=None, ge=0.01, le=0.99),
    imgsz: int | None = Form(default=None, ge=320, le=3840),
    two_stage: bool | None = Form(default=None),
    associate: bool | None = Form(default=None),
    visualize: bool = Form(default=False, description="附带服务端渲染的标注图 base64"),
):
    """带参数覆盖的调试推理：上传图片（file）与数据集图片（dataset_path）二选一，都不给则 400。

    conf/iou/imgsz/two_stage/associate 为 None 时沿用服务配置；推理走独立的
    DebugDetectorCache（按参数签名缓存检测器实例，最多 3 份 LRU），不写难例库、
    不复用全局推理信号量——任何覆盖都不会串到 app.state.detector 主检测器。
    图片为空 400、超上限 413；检测器加载失败 422。

    已知限制（本机开发工具，接受）：multipart 表单由 FastAPI 在进入本函数前解析，
    Starlette 对文件分片落盘无大小上限，chunked 上传会先整体写入临时盘——与
    业务单图接口不同，这里无法在读体阶段拦截；调试台仅本机访问且非生产链路，
    不为此加中间件。
    """
    settings = request.app.state.settings

    if file is not None and file.filename:
        # 有界读取（与业务单图接口 _read_upload 同一纪律）：最多读 max+1 字节，
        # 超限由下方统一的 413 校验拦截，不把超大上传整体读进内存
        data = await file.read(settings.max_upload_bytes + 1)
        source = {"kind": "upload", "name": file.filename}
    elif dataset_path:
        path = _safe_image_path(request, dataset_path)
        data = await asyncio.to_thread(path.read_bytes)
        source = {"kind": "dataset", "name": dataset_path}
    else:
        raise errors.bad_request("请上传图片（file）或指定数据集图片（dataset_path）")

    if not data:
        raise errors.bad_request(f"图片内容为空: {source['name']}")
    if len(data) > settings.max_upload_bytes:
        raise errors.file_too_large(
            f"图片 {source['name']} 大小 {len(data) / 1024 / 1024:.2f} MB "
            f"超过上限 {settings.max_upload_mb:.1f} MB"
        )

    overrides = DetectorOverrides(
        conf=conf, iou=iou, imgsz=imgsz, two_stage=two_stage, associate=associate
    )
    cache = _cache(request)
    payload = await asyncio.to_thread(
        cache.infer,
        data,
        overrides,
        request_id=getattr(request.state, "request_id", None),
        visualize=visualize,
    )
    payload["source"] = source
    return ok(payload)


@router.post("/detectors/reload", summary="清空调试检测器缓存（训练出新权重后重新发现）")
def reload_detectors(request: Request):
    """清空调试检测器缓存：训练/导出产出新权重后无需重启，下次调试推理重新发现 models/ 下的文件。"""
    cleared = _cache(request).invalidate()
    return ok({"cleared": cleared, "models": debug_env.list_models()})


# ---------------------------------------------------------------------------
# 脚本任务（训练 / 评估 / 导出）
# ---------------------------------------------------------------------------

@router.get("/tasks", summary="脚本任务列表（新的在前，不含日志正文）")
def list_tasks(request: Request):
    """脚本任务列表：新任务在前，仅返回元信息不含日志正文。"""
    return ok(_jobs(request).list())


@router.post("/tasks", status_code=202, summary="启动训练 / 评估 / 导出任务")
def start_task(request: Request, payload: DebugTaskRequest):
    """启动训练/评估/导出脚本任务（202）：仅接收结构化参数，argv 由服务端拼装；并发达到上限时 429。"""
    job = _jobs(request).start(payload)
    return ok(job.to_dict(cursor=job.total_lines))


@router.get("/tasks/{job_id}", summary="任务状态与增量日志（cursor=上次的 next_cursor）")
def get_task(request: Request, job_id: str, cursor: int = Query(0, ge=0)):
    """任务状态与增量日志：cursor 传上次响应的 next_cursor（绝对行号），只返回新增行；任务不存在 404。"""
    return ok(_jobs(request).snapshot(job_id, cursor=cursor))


@router.post("/tasks/{job_id}/stop", summary="停止任务（结束整棵进程树）")
def stop_task(request: Request, job_id: str):
    """停止任务：结束整棵进程树（含 dataloader worker 等子进程）；任务不存在 404、已结束 400。"""
    job = _jobs(request).stop(job_id)
    return ok(job.to_dict())


@router.get("/tasks/{job_id}/log", summary="下载任务完整日志")
def download_task_log(request: Request, job_id: str):
    """下载任务完整日志（attachment 下载）；任务不存在 404。"""
    manager = _jobs(request)
    # 优先流式返回落盘文件：长训练日志可达数百 MB，不应整段读进内存
    path = manager.log_file(job_id)
    if path is not None:
        return FileResponse(
            path,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{job_id}.log"'},
        )
    # 兜底：落盘文件缺失（如日志目录不可写）时返回内存缓冲
    text = manager.log_text(job_id)
    return Response(
        content=text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{job_id}.log"'},
    )
