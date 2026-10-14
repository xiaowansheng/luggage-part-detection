"""接口数据模型（设计文档 7.1 接口字段约定）。"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Detection(BaseModel):
    suitcase_id: int = Field(
        default=0, description="归属行李箱实例；第一版不关联，统一为 0（占位字段）"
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


# 任务状态机（设计文档 V1.2 7.4）：PENDING -> PROCESSING -> SUCCESS | FAILED
BatchStatus = Literal["PENDING", "PROCESSING", "SUCCESS", "FAILED"]


class BatchImageResult(BaseModel):
    filename: str
    status: Literal["ok", "failed"]
    request_id: Optional[str] = None
    image_id: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    detections: Optional[list[Detection]] = None
    inference_time_ms: Optional[float] = None
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class BatchJobProgress(BaseModel):
    total: int
    processed: int
    succeeded: int
    failed: int


class BatchJobData(BaseModel):
    job_id: str
    status: BatchStatus
    accepted: int
    progress: BatchJobProgress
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
    first_batch: bool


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
