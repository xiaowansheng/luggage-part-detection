"""接口数据模型（设计文档 7.1 接口字段约定）。"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Detection(BaseModel):
    """单个检测框：类别、置信度、原图像素坐标与部件-箱体归属（设计文档 4.5）。"""
    suitcase_id: int = Field(
        default=0,
        description=(
            "归属行李箱实例：0 = 未启用关联（默认，SUITCASE_ASSOCIATE=false）；"
            "-1 = 无法判定归属，或 luggage_tray / backpack 等 9 类整箱/包裹标签"
            "不参与关联的类别；"
            "1~N = 按 x 从左到右排序的第 N 个 suitcase_body 实例（设计文档 4.5）"
        ),
    )
    class_id: int = Field(description="类别 ID，对应 configs/classes.yaml")
    class_name: str = Field(description="类别英文名")
    confidence: float = Field(ge=0.0, le=1.0, description="置信度")
    bbox: list[float] = Field(
        min_length=4, max_length=4, description="[x1, y1, x2, y2]，原图像素坐标，左上角为原点"
    )


class DetectData(BaseModel):
    """单图识别结果（设计文档 7.1）。"""
    request_id: str  # 请求追踪 id：透传调用方 X-Request-ID 或服务端生成
    image_id: str  # 本次推理的图片唯一 id
    image_width: int  # 原图宽（像素）：以服务端实际加载的图为准
    image_height: int  # 原图高（像素）
    model_version: str  # 模型版本号（models/<版本>/ 目录名或 meta.json，配置可覆盖）
    detections: list[Detection]  # 检测框列表（按置信度降序）
    inference_time_ms: float = Field(
        description="纯模型推理耗时（毫秒）：仅模型前向，不含预处理与后处理（各后端口径一致）"
    )
    total_time_ms: float = Field(
        description=(
            "服务端处理耗时（毫秒）：校验、解码、预处理、推理、后处理、结果构建"
            "与可视化（如请求）；不含请求体读取/Base64 解码、响应校验与序列化、难例落盘"
        )
    )
    warnings: list[str] = Field(default_factory=list, description="输入规格类告警（非错误）")
    visualization_base64: Optional[str] = Field(
        default=None, description="visualize=true 时返回 PNG 检测标注图的 base64"
    )


class BatchSubmitData(BaseModel):
    """批量任务受理响应（HTTP 202，设计文档 7.1）：凭 job_id 轮询进度与结果。"""
    job_id: str  # 任务唯一 id（"job-" 前缀 + 随机 hex）
    status: Literal["PENDING", "PROCESSING"] = "PENDING"  # 提交瞬间的任务状态
    accepted: int = Field(description="接受的图片数量")
    poll_url: str = Field(description="轮询地址")


# 单图 Base64 上传请求体（设计文档 V1.3 7.1：单图接口支持二进制文件流或 Base64）
class DetectBase64Request(BaseModel):
    """单图 Base64 上传的请求体；base64 非法/解码后为空按 400/422 处理（见 api/detect.py）。"""
    image_base64: str = Field(description="图片内容的 base64 编码（不含 data: 前缀）")
    filename: Optional[str] = Field(
        default=None, description="可选文件名，仅用于日志与错误提示"
    )


# 单图路径识别请求体：按服务端可访问的图片路径 / URL 引用图片，不传图片文件
class DetectPathRequest(BaseModel):
    """单图路径识别请求体；引用拉取与安全校验复用批量接口的 fetcher。"""
    image_path: str = Field(
        description=(
            "图片路径：http(s) URL，或 SUITCASE_BATCH_LOCAL_DIR 白名单目录内的"
            "本地路径（支持相对路径与 file:// URL）"
        )
    )


# 批量提交请求体（设计文档 V1.3 7.1：批量接口仅接收图片 URL / 内网路径列表）
class BatchSubmitRequest(BaseModel):
    """批量提交请求体；引用的可达性与白名单校验在 Worker 拉取阶段逐张判定。"""
    images: list[str] = Field(
        description="图片引用列表：对象存储 URL（http/https）或白名单内的内网共享路径"
    )


# 任务状态机（设计文档 V1.3 7.4）：
# PENDING -> PROCESSING -> SUCCESS | PARTIAL_SUCCESS（部分图片失败） | FAILED（任务级失败）
BatchStatus = Literal["PENDING", "PROCESSING", "SUCCESS", "PARTIAL_SUCCESS", "FAILED"]


class BatchImageResult(BaseModel):
    """逐图结果：status=ok 时填推理字段，failed 时填 error/error_code（V1.3 7.4）。"""
    filename: str = Field(description="提交时的图片引用（URL / 路径）")
    status: Literal["ok", "failed"]  # 单图结果，与任务整体状态（BatchStatus）相互独立
    request_id: Optional[str] = None  # 成功时才有：该图推理的 request_id
    image_id: Optional[str] = None  # 成功时才有
    image_width: Optional[int] = None  # 成功时才有：原图宽（像素）
    image_height: Optional[int] = None  # 成功时才有：原图高（像素）
    detections: Optional[list[Detection]] = None  # 成功时才有：该图检测框
    inference_time_ms: Optional[float] = None  # 成功时才有：纯模型推理耗时（毫秒）
    warnings: list[str] = Field(default_factory=list)  # 输入规格类告警（成功时可能有，失败时为空）
    error: Optional[str] = None  # 失败时才有：可直接展示的失败原因
    error_code: Optional[int] = Field(
        default=None,
        description="失败图片的独立错误码（V1.3 7.4）：400 引用无效/下载失败、"
        "413 超大小上限、415 格式不支持、422 解码失败、500 内部错误",
    )


class BatchJobProgress(BaseModel):
    """轮询时返回的处理进度计数。"""
    total: int  # 提交时的图片总数
    processed: int  # 已处理数（成功 + 失败）
    succeeded: int  # 处理成功数
    failed: int  # 处理失败数（逐图失败不终止任务）


class BatchJobSummary(BaseModel):
    """任务结束后的汇总（设计文档 V1.3 7.4：summary 区分成功/失败计数）。"""

    succeeded_count: int
    failed_count: int


class BatchJobData(BaseModel):
    """批量任务轮询响应；状态机语义见上方 BatchStatus 注释。"""
    job_id: str
    status: BatchStatus
    # 提交请求的 request_id（设计文档 7.4：job_id 与 request_id 关联留存供审计）
    request_id: Optional[str] = None
    accepted: int  # 受理的图片数（= 提交时的引用列表长度）
    progress: BatchJobProgress  # 处理进度计数
    summary: Optional[BatchJobSummary] = Field(
        default=None, description="任务结束后返回成功/失败计数；进行中为 null"
    )
    created_at: float = Field(description="任务创建时间戳（秒）")
    updated_at: float  # 最后一次状态变更时间戳（秒）：过期清理（TTL）以它为准
    results: Optional[list[BatchImageResult]] = Field(
        default=None, description="任务结束后返回逐图结果；进行中为 null"
    )
    error: Optional[str] = None  # 仅任务级失败（FAILED）时非空：整体失败原因（如服务重启）


class ModelInfoClass(BaseModel):
    """类别表条目（对应 configs/classes.yaml 的一个类别）。"""
    id: int  # 权威类别 id：检测结果的 class_id 与之一致
    name: str  # 类别英文名（模型输出类别名映射用）
    cn_name: str  # 类别中文名（可视化标注用）
    # V1.7 起 15 类类别集合即标注与训练范围，该字段恒为 true，保留以兼容既有调用方
    first_batch: bool = Field(description="是否属标注/训练范围；V1.7 起恒为 true")
    stage: int = Field(
        description="两阶段职责分层（V1.3 4.4）：1 = 大目标（一阶段全图），2 = 小目标（二阶段裁剪放大）"
    )


class ModelInfoData(BaseModel):
    """GET /model/info 响应：模型版本、类别表与当前生效的运行配置。"""
    model_version: str  # 模型版本（meta.json / 目录名，配置可覆盖）
    backend: str  # 实际后端：ultralytics / onnx / mock / two-stage(...)
    device: str  # 推理设备：cpu / cuda / cuda:N / mock
    inference_image_size: int  # 推理输入分辨率（正方形边长，像素）
    conf_threshold: float  # 置信度阈值
    iou_threshold: float  # NMS 的 IoU 阈值
    classes: list[ModelInfoClass]  # 类别表（与 configs/classes.yaml 一致）
    class_count: int  # 类别总数


class HealthData(BaseModel):
    """GET /health 响应：服务存活探针 + 当前加载模型快照。"""
    status: Literal["ok"] = "ok"  # 恒为 ok（服务不可达时调用方拿不到响应体）
    backend: str  # 实际后端类型
    model_version: str  # 当前加载的模型版本
    uptime_seconds: float  # 进程存活时长（秒，保留一位小数）
