"""调试台接口数据模型。

调试台是本地开发工具（可用 SUITCASE_DEBUG_PAGE_ENABLED=false 关闭），
不承担对外业务契约，字段可以随开发需要调整；但**脚本任务只接受结构化参数**——
前端不传命令行，只传 kind + 数值/枚举，由服务端拼 argv，避免任意命令执行。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DebugTaskKind = Literal["train", "evaluate", "export"]


class DebugTaskRequest(BaseModel):
    kind: DebugTaskKind = Field(description="train=训练 / evaluate=评估 / export=导出 ONNX")

    # ---- 训练参数（缺省走 configs/train.yaml，仅调试时覆盖）----
    epochs: int | None = Field(default=None, ge=1, le=500, description="覆盖 train.epochs")
    batch: int | None = Field(default=None, ge=1, le=256, description="覆盖 train.batch")
    imgsz: int | None = Field(
        default=None, ge=320, le=3840, description="覆盖 model.imgsz（导出时=导出分辨率）"
    )
    device: str | None = Field(
        default=None,
        pattern=r"^(auto|cpu|cuda(:\d+)?|\d+)$",
        description="覆盖 train.device：auto / cpu / cuda / cuda:0 / 0",
    )
    resume: bool = Field(default=False, description="从上次中断处继续训练")
    allow_random_split: bool = Field(
        default=False, description="文件名无批次前缀时允许随机划分（评估会偏乐观）"
    )

    # ---- 评估参数 ----
    split: Literal["train", "val", "test"] = "test"

    # ---- 评估 / 导出：权重路径（相对仓库根，空 = 脚本自动发现最新版本）----
    weights: str = ""

    # ---- 导出参数 ----
    head: Literal["one-to-many", "end-to-end"] = "one-to-many"
    no_dynamic: bool = False

    @field_validator("weights")
    @classmethod
    def _check_weights(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return value
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("weights 需为仓库内相对路径（如 models/suitcase-parts-v1/weights/best.pt）")
        if path.suffix.lower() not in (".pt", ".onnx"):
            raise ValueError("weights 只支持 .pt / .onnx")
        return value
