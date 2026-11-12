"""难例触发捕获与落盘（设计文档 V1.2 5.5：一期实现触发捕获与落盘）。

触发规则：
- low_confidence：存在置信度落在低置信窗口（设计口径 [0.30, 0.50)）的检测
  （误检/漏检高发区）。调用方按推理阈值自适应下限 max(0.30, conf_threshold)：
  阈值高于 0.30 时窗口收窄避免死区；阈值 ≥ 0.50 时窗口为空、该触发器停用
  （见 run_inference）。
- structural_conflict:handle_overlap：fixed_handle 与 telescopic_handle 框 IoU > 0.8
  （V1.3 起 top/side_handle 合并为 fixed_handle）。
- structural_conflict:wheel_count：单个 suitcase_body 范围内检出超过 8 个行李箱轮子。

落盘内容：原图 + JSON 元数据（触发原因、涉及类别、检测结果、request_id），
按「触发原因 + 涉及类别」两级分桶存放（设计文档 5.5：按触发原因与类别分桶）；
业务反馈渠道（POST /api/v1/feedback）为二期内容，本期通过日志渠道收集。
落盘失败只记日志，不影响接口响应。
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from PIL import Image

from app.config import Settings, resolve_path
from app.services.association import box_iou, center, point_inside
from app.utils.classes import ClassCatalog

logger = logging.getLogger(__name__)

LOW_CONF_RANGE = (0.30, 0.50)  # [low, high)：默认低置信窗口
HANDLE_IOU_LIMIT = 0.8
MAX_WHEELS_PER_BODY = 8


class _DetectionLike(Protocol):
    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class HardExampleReason:
    label: str  # low_confidence / structural_conflict:handle_overlap / structural_conflict:wheel_count
    bucket: str  # 一级桶：low_confidence / structural_conflict
    classes: tuple[str, ...]  # 二级桶：涉及的类别名（按字母序）


def detect_reasons(
    detections: Sequence[_DetectionLike],
    catalog: ClassCatalog,
    low_conf: tuple[float, float] | None = LOW_CONF_RANGE,
) -> list[HardExampleReason]:
    """返回触发原因列表（空列表 = 非难例）。

    low_conf：低置信窗口 (low, high)，None = 停用该触发器；
    调用方（run_inference）会按推理阈值自适应下限，避免阈值 ≥ 0.5 时
    窗口永不触发的死区。
    """
    reasons: list[HardExampleReason] = []

    if low_conf is not None:
        low, high = low_conf
        marginal_classes = {
            catalog.names[d.class_id] for d in detections if low <= d.confidence < high
        }
        if marginal_classes:
            reasons.append(
                HardExampleReason(
                    "low_confidence", "low_confidence", tuple(sorted(marginal_classes))
                )
            )

    id_fixed = catalog.by_name("fixed_handle")
    id_tele = catalog.by_name("telescopic_handle")
    id_body = catalog.by_name("suitcase_body")
    id_wheel = catalog.by_name("suitcase_wheel")

    if id_fixed and id_tele:
        tops = [d for d in detections if d.class_id == id_fixed.id]
        teles = [d for d in detections if d.class_id == id_tele.id]
        if any(box_iou(a.bbox, b.bbox) > HANDLE_IOU_LIMIT for a in tops for b in teles):
            reasons.append(
                HardExampleReason(
                    "structural_conflict:handle_overlap",
                    "structural_conflict",
                    tuple(sorted((id_fixed.name, id_tele.name))),
                )
            )

    if id_body and id_wheel:
        bodies = [d for d in detections if d.class_id == id_body.id]
        wheels = [d for d in detections if d.class_id == id_wheel.id]
        for body in bodies:
            count = sum(1 for w in wheels if point_inside(*center(w.bbox), body.bbox))
            if count > MAX_WHEELS_PER_BODY:
                reasons.append(
                    HardExampleReason(
                        "structural_conflict:wheel_count",
                        "structural_conflict",
                        (id_wheel.name,),
                    )
                )
                break

    return reasons


def save_hard_example(
    settings: Settings,
    image: Image.Image,
    result: dict,
    reasons: Sequence[HardExampleReason],
) -> Path | None:
    """把难例写入难例库；返回写出的 JSON 路径，失败返回 None。

    多个原因同时命中时按第一个原因的桶存放，全部原因记入元数据。
    """
    if not reasons:
        return None
    primary = reasons[0]
    out_dir = resolve_path(settings.hard_example_dir) / primary.bucket / "+".join(primary.classes)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{time.strftime('%Y%m%d_%H%M%S')}_{result.get('image_id', 'unknown')}"
        img_path = out_dir / f"{stem}.jpg"
        meta = {
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "request_id": result.get("request_id"),
            "image_id": result.get("image_id"),
            "model_version": result.get("model_version"),
            "reasons": [
                {"label": r.label, "classes": list(r.classes)} for r in reasons
            ],
            "detections": result.get("detections"),
            "inference_time_ms": result.get("inference_time_ms"),
        }
        image.save(img_path, format="JPEG", quality=90)
        json_path = out_dir / f"{stem}.json"
        json_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return json_path
    except Exception as exc:
        logger.warning("难例落盘失败（不影响接口响应）: %s", exc)
        return None
