"""接口数据模型（设计文档 7.1 接口字段约定）。"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Detection(BaseModel):
    suitcase_id: int = Field(
        default=0,
        description=(
            "归属行李箱实例：0 = 未启用关联（默认，SUITCASE_ASSOCIATE=false）；"
            "-1 = 无法判定归属，或 luggage_tray / backpack 等不参与关联的类别；"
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
    request_id: str
    image_id: str
    image_width: int
    image_height: int
    model_version: str
    detections: list[Detection]
    inference_time_ms: float = Field(description="纯模型推理耗时（毫秒）")
    total_time_ms: float = Field(
        description="服务端整段处理耗时（毫秒）：校验、解码、预处理、推理、后处理与结果构建"
    )
    warnings: list[str] = Field(default_factory=list, description="输入规格类告警（非错误）")
    visualization_base64: Optional[str] = Field(
        default=None, description="visualize=true 时返回 PNG 检测标注图的 base64"
    )


class BatchSubmitData(BaseModel):
    job_id: str
    status: Literal["PENDING", "PROCESSING"] = "PENDING"
    accepted: int = Field(description="接受的图片数量")
    poll_url: str = Field(description="轮询地址")


# 单图 Base64 上传请求体（设计文档 V1.3 7.1：单图接口支持二进制文件流或 Base64）
class DetectBase64Request(BaseModel):
    image_base64: str = Field(description="图片内容的 base64 编码（不含 data: 前缀）")
    filename: Optional[str] = Field(
        default=None, description="可选文件名，仅用于日志与错误提示"
    )


# 批量提交请求体（设计文档 V1.3 7.1：批量接口仅接收图片 URL / 内网路径列表）
class BatchSubmitRequest(BaseModel):
    images: list[str] = Field(
        description="图片引用列表：对象存储 URL（http/https）或白名单内的内网共享路径"
    )


# 任务状态机（设计文档 V1.3 7.4）：
# PENDING -> PROCESSING -> SUCCESS | PARTIAL_SUCCESS（部分图片失败） | FAILED（任务级失败）
BatchStatus = Literal["PENDING", "PROCESSING", "SUCCESS", "PARTIAL_SUCCESS", "FAILED"]


class BatchImageResult(BaseModel):
    filename: str = Field(description="提交时的图片引用（URL / 路径）")
    status: Literal["ok", "failed"]
    request_id: Optional[str] = None
    image_id: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    detections: Optional[list[Detection]] = None
    inference_time_ms: Optional[float] = None
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    error_code: Optional[int] = Field(
        default=None,
        description="失败图片的独立错误码（V1.3 7.4）：400 引用无效/下载失败、"
        "413 超大小上限、415 格式不支持、422 解码失败、500 内部错误",
    )


class BatchJobProgress(BaseModel):
    total: int
    processed: int
    succeeded: int
    failed: int


class BatchJobSummary(BaseModel):
    """任务结束后的汇总（设计文档 V1.3 7.4：summary 区分成功/失败计数）。"""

    succeeded_count: int
    failed_count: int


class BatchJobData(BaseModel):
    job_id: str
    status: BatchStatus
    # 提交请求的 request_id（设计文档 7.4：job_id 与 request_id 关联留存供审计）
    request_id: Optional[str] = None
    accepted: int
    progress: BatchJobProgress
    summary: Optional[BatchJobSummary] = Field(
        default=None, description="任务结束后返回成功/失败计数；进行中为 null"
    )
    created_at: float = Field(description="任务创建时间戳（秒）")
    updated_at: float
    results: Optional[list[BatchImageResult]] = Field(
        default=None, description="任务结束后返回逐图结果；进行中为 null"
    )
    error: Optional[str] = None


class ModelInfoClass(BaseModel):
    id: int
    name: str
    cn_name: str
    # V1.6 起类别集合即标注与训练范围，该字段恒为 true，保留以兼容既有调用方
    first_batch: bool = Field(description="是否属标注/训练范围；V1.6 起恒为 true")
    stage: int = Field(
        description="两阶段职责分层（V1.3 4.4）：1 = 大目标（一阶段全图），2 = 小目标（二阶段裁剪放大）"
    )


class ModelInfoData(BaseModel):
    model_version: str
    backend: str
    device: str
    inference_image_size: int
    conf_threshold: float
    iou_threshold: float
    classes: list[ModelInfoClass]
    class_count: int


class HealthData(BaseModel):
    status: Literal["ok"] = "ok"
    backend: str
    model_version: str
    uptime_seconds: float
