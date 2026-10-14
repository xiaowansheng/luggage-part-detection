"""检测后端与推理流水线（设计文档 3·推理服务、4·核心算法、7.3·推理处理流程）。

提供三种后端：
- UltralyticsDetector：加载 .pt 权重，训练与基线验证阶段优先（设计文档 8）。
- OnnxDetector：加载 ONNX Runtime，CPU/部署场景；自行实现 letterbox 预处理、
  置信度过滤、NMS 与坐标还原，对应设计文档 7.3 的 1~6 步。
- MockDetector：无模型文件时的确定性假检测，用于接口开发与测试。
"""
from __future__ import annotations

import base64
import io
import logging
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings, resolve_path
from app.services.association import assign_suitcase_ids
from app.services.hard_examples import detect_reasons, save_hard_example
from app.utils.classes import ClassCatalog
from app.utils.image import (
    LetterboxResult,
    letterbox,
    new_image_id,
    new_request_id,
    restore_boxes,
    validate_and_load,
)
from app.utils.model_meta import load_meta, resolve_version
from app.utils.visualization import DrawItem, draw_detections

logger = logging.getLogger(__name__)


@dataclass
class RawDetection:
    class_id: int  # classes.yaml 权威 id
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2，原图像素坐标
    suitcase_id: int = 0  # 部件-箱体关联（设计文档 V1.2 4.5）：0 未启用 / -1 未知 / 1~N 箱体编号


class BaseDetector(ABC):
    backend: str = "abstract"

    def __init__(self, catalog: ClassCatalog, settings: Settings):
        self.catalog = catalog
        self.settings = settings
        self.model_version = settings.model_version

    @abstractmethod
    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        """返回（检测结果列表, 纯推理耗时毫秒）。"""

    def info(self) -> dict:
        return {
            "model_version": self.model_version,
            "backend": self.backend,
            "device": self.device_name,
            "inference_image_size": self.imgsz,
            "conf_threshold": self.settings.conf_threshold,
            "iou_threshold": self.settings.iou_threshold,
            "classes": [
                {"id": c.id, "name": c.name, "cn_name": c.cn_name, "first_batch": c.first_batch}
                for c in self.catalog.classes
            ],
            "class_count": len(self.catalog.classes),
        }

    @property
    def device_name(self) -> str:
        return getattr(self, "_device", "cpu")

    @property
    def imgsz(self) -> int:
        return getattr(self, "_imgsz", self.settings.inference_image_size)


# ---------------------------------------------------------------------------
# 模型发现与设备解析
# ---------------------------------------------------------------------------

def discover_model_file(models_root: str | Path = "models") -> Path | None:
    """在 models/<版本>/weights/ 下自动发现可用权重，优先 ONNX（部署友好）。"""
    root = resolve_path(models_root)
    if not root.exists():
        return None
    candidates: list[Path] = []
    for weights_dir in sorted(root.glob("*/weights")):
        for name in ("model.onnx", "best.onnx", "best.pt", "last.pt"):
            p = weights_dir / name
            if p.exists():
                candidates.append(p)
                break
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _resolve_device(name: str) -> str:
    if name and name != "auto":
        return name
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------------------
# Ultralytics 后端（.pt）
# ---------------------------------------------------------------------------

class UltralyticsDetector(BaseDetector):
    backend = "ultralytics"

    def __init__(self, weights: Path, catalog: ClassCatalog, settings: Settings):
        super().__init__(catalog, settings)
        from ultralytics import YOLO  # 延迟导入，服务端可不装训练依赖

        meta = load_meta(weights)
        self.model_version = resolve_version(weights, settings.model_version)
        self._imgsz = int(meta.get("imgsz") or settings.inference_image_size)
        self._device = _resolve_device(settings.device)
        self.model = YOLO(str(weights))
        # 检查类别映射：模型类别名 -> 权威类别 id
        self._name_to_id = {c.name: c.id for c in catalog.classes}
        ckpt_names = dict(self.model.names)
        unknown = [n for n in ckpt_names.values() if n not in self._name_to_id]
        if unknown:
            logger.warning("模型中存在类别体系之外的类别，将忽略: %s", unknown)
        logger.info(
            "UltralyticsDetector 已加载 %s (version=%s, imgsz=%d, device=%s)",
            weights, self.model_version, self._imgsz, self._device,
        )

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        t0 = time.perf_counter()
        results = self.model.predict(
            source=image,
            imgsz=self._imgsz,
            conf=self.settings.conf_threshold,
            iou=self.settings.iou_threshold,
            device=self._device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detections: list[RawDetection] = []
        if not results:
            return detections, elapsed_ms
        for box in results[0].boxes:
            class_name = self.model.names[int(box.cls.item())]
            class_id = self._name_to_id.get(class_name)
            if class_id is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            detections.append(
                RawDetection(
                    class_id=class_id,
                    confidence=float(box.conf.item()),
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections, elapsed_ms


# ---------------------------------------------------------------------------
# ONNX Runtime 后端
# ---------------------------------------------------------------------------

def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """单类别 NMS，输入 xyxy 像素坐标。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def multiclass_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
    max_det: int = 300,
) -> list[int]:
    """按类别分别做 NMS 后合并，按置信度排序，最多保留 max_det 个。"""
    if len(boxes) == 0:
        return []
    keep: list[int] = []
    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        kept = nms_numpy(boxes[idx], scores[idx], iou_threshold)
        keep.extend(idx[k] for k in kept)
    keep.sort(key=lambda i: -scores[i])
    return keep[:max_det]


class OnnxDetector(BaseDetector):
    backend = "onnx"

    def __init__(self, weights: Path, catalog: ClassCatalog, settings: Settings):
        super().__init__(catalog, settings)
        import onnxruntime as ort

        meta = load_meta(weights)
        self.model_version = resolve_version(weights, settings.model_version)
        self._device = _resolve_device(settings.device)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(weights), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape  # e.g. ['batch',3,1280,1280]
        static_hw = [v for v in input_shape[2:4] if isinstance(v, int)]
        self._imgsz = int(static_hw[-1]) if static_hw else int(
            meta.get("imgsz") or settings.inference_image_size
        )

        output_shape = self.session.get_outputs()[0].shape
        if len(output_shape) == 2 and isinstance(output_shape[1], int) and output_shape[1] > 4:
            num_classes = output_shape[1] - 4
        elif len(output_shape) == 3 and isinstance(output_shape[1], int) and output_shape[1] > 4:
            num_classes = output_shape[1] - 4
        else:
            num_classes = len(catalog.classes)
        if num_classes != len(catalog.classes):
            logger.warning(
                "ONNX 输出类别数 %d 与类别体系 %d 不一致，按输出通道数截断/忽略",
                num_classes, len(catalog.classes),
            )
        self.num_classes = min(num_classes, len(catalog.classes))
        logger.info(
            "OnnxDetector 已加载 %s (version=%s, imgsz=%d, device=%s)",
            weights, self.model_version, self._imgsz, self._device,
        )

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        t0 = time.perf_counter()
        lb: LetterboxResult = letterbox(image, self._imgsz)
        # HWC RGB uint8 -> NCHW float32 /255
        tensor = lb.image.astype(np.float32) / 255.0
        tensor = tensor.transpose(2, 0, 1)[None, ...]

        outputs = self.session.run(None, {self.input_name: tensor})
        preds = outputs[0]
        if preds.ndim == 3:  # (1, 4+nc, N) -> (N, 4+nc)
            preds = preds[0].T

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4 : 4 + self.num_classes]
        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores.max(axis=1)

        mask = confidences >= self.settings.conf_threshold
        if not mask.any():
            return [], elapsed_ms

        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # 中心点 xywh -> 角点 xyxy（letterbox 输入空间）
        cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        boxes_xyxy = np.stack(
            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1
        ).astype(np.float32)

        keep = multiclass_nms(boxes_xyxy, confidences, class_ids, self.settings.iou_threshold)
        # 坐标还原：去填充偏移 -> 除缩放系数 -> 裁剪到原图（设计文档 7.3）
        boxes_orig = restore_boxes(boxes_xyxy[keep], lb, image.size[0], image.size[1])

        detections = [
            RawDetection(
                class_id=int(class_ids[k]),
                confidence=float(confidences[k]),
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            )
            for k, b in zip(keep, boxes_orig)
        ]
        return detections, elapsed_ms


# ---------------------------------------------------------------------------
# Mock 后端（无权重时的开发联调假检测）
# ---------------------------------------------------------------------------

class MockDetector(BaseDetector):
    """基于图片哈希的确定性假检测：同图同结果，不依赖任何模型文件。"""

    backend = "mock"

    def __init__(self, catalog: ClassCatalog, settings: Settings):
        super().__init__(catalog, settings)
        self.model_version = settings.model_version or "suitcase-parts-mock-v0"
        self._device = "mock"
        self._imgsz = settings.inference_image_size
        logger.warning("使用 mock 后端（未找到模型文件或显式指定 mock），检测结果不可用于业务")

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        t0 = time.perf_counter()
        w, h = image.size
        thumb = image.resize((64, 64))
        seed = int(sha256(thumb.tobytes()).hexdigest()[:16], 16)
        rng = random.Random(seed)

        def jitter(center: float, span: float) -> float:
            return center + rng.uniform(-span, span)

        def box(x1r, y1r, x2r, y2r, cls_name):
            meta = self.catalog.by_name(cls_name)
            return RawDetection(
                class_id=meta.id,
                confidence=round(0.78 + rng.random() * 0.19, 4),
                bbox=(
                    round(x1r * w, 1),
                    round(y1r * h, 1),
                    round(x2r * w, 1),
                    round(y2r * h, 1),
                ),
            )

        body_x1, body_y1 = jitter(0.25, 0.03), jitter(0.16, 0.03)
        body_x2, body_y2 = jitter(0.75, 0.03), jitter(0.84, 0.04)
        detections = [box(body_x1, body_y1, body_x2, body_y2, "suitcase_body")]

        cx = (body_x1 + body_x2) / 2
        detections.append(box(cx - 0.025, 0.02, cx + 0.025, body_y1 + 0.12, "telescopic_handle"))
        detections.append(box(cx - 0.07, body_y1 - 0.02, cx + 0.07, body_y1 + 0.04, "top_handle"))

        n_wheels = 2 + rng.randrange(3)
        for i in range(n_wheels):
            fx = 0.25 + (0.5 / max(n_wheels - 1, 1)) * i if n_wheels > 1 else 0.5
            fx = jitter(fx, 0.02)
            r = rng.uniform(0.028, 0.042)
            detections.append(box(fx - r, body_y2 - r * 0.4, fx + r, body_y2 + r * 1.6, "wheel"))

        if rng.random() < 0.6:
            tx = jitter(0.66, 0.04)
            ty = jitter(0.42, 0.05)
            detections.append(box(tx, ty, tx + 0.06, ty + 0.09, "luggage_tag"))
        if rng.random() < 0.4:
            sx = jitter(0.45, 0.08)
            detections.append(box(sx - 0.045, body_y1, sx + 0.045, body_y2, "strap"))

        elapsed = (time.perf_counter() - t0) * 1000.0
        return detections, round(max(elapsed, 0.05) + rng.random() * 1.5, 2)


# ---------------------------------------------------------------------------
# 工厂与推理流水线
# ---------------------------------------------------------------------------

def create_detector(settings: Settings, catalog: ClassCatalog) -> BaseDetector:
    backend = settings.backend
    weights: Path | None = None
    if backend in ("auto", "ultralytics", "onnx"):
        if settings.model_path:
            weights = resolve_path(settings.model_path)
            if not weights.exists():
                raise FileNotFoundError(f"模型文件不存在: {weights}")
        else:
            weights = discover_model_file("models")

    if backend == "mock" or (backend == "auto" and weights is None):
        if backend != "mock":
            logger.warning("auto 后端未发现模型文件，回退到 mock")
        return MockDetector(catalog, settings)

    suffix = weights.suffix.lower()  # type: ignore[union-attr]
    if backend == "onnx" or (backend == "auto" and suffix == ".onnx"):
        return OnnxDetector(weights, catalog, settings)  # type: ignore[arg-type]
    if suffix != ".pt":
        raise ValueError(f"不支持的模型文件后缀: {weights}")
    return UltralyticsDetector(weights, catalog, settings)  # type: ignore[arg-type]


def run_inference(
    detector: BaseDetector,
    image_bytes: bytes,
    *,
    request_id: str | None = None,
    visualize: bool = False,
) -> dict:
    """单图完整流水线：校验 -> 预处理+推理+后处理 -> 结构化结果（设计文档 7.3）。

    耗时口径：inference_time_ms 仅模型推理；total_time_ms 为服务端整段处理
    （校验、解码、预处理、推理、后处理与结果构建），对应设计文档 7.2 的
    端到端延迟口径（网络传输与序列化需在客户端/网关侧另测）。
    """
    t_total = time.perf_counter()
    catalog, settings = detector.catalog, detector.settings
    loaded = validate_and_load(
        image_bytes,
        max_bytes=settings.max_upload_bytes,
        max_long_side=settings.max_image_long_side,
        min_long_side=settings.min_image_long_side,
        downscale_oversize=settings.downscale_oversize,
    )
    detections, infer_ms = detector.detect(loaded.image)

    # 部件-箱体几何关联（设计文档 V1.2 4.5：默认关闭，开启后 1~N / -1）
    if settings.associate:
        assign_suitcase_ids(detections, catalog.by_name("suitcase_body").id)

    items = sorted(detections, key=lambda d: -d.confidence)
    det_dicts = [
        {
            "suitcase_id": d.suitcase_id,
            "class_id": d.class_id,
            "class_name": catalog.names[d.class_id],
            "confidence": round(d.confidence, 4),
            "bbox": [round(v, 1) for v in d.bbox],
        }
        for d in items
    ]

    visualization_base64: str | None = None
    if visualize and det_dicts:
        drawn = draw_detections(
            loaded.image,
            [
                DrawItem(d.class_id, catalog.names[d.class_id], d.confidence, d.bbox)
                for d in items
            ],
            catalog,
        )
        buf = io.BytesIO()
        drawn.save(buf, format="PNG")
        visualization_base64 = base64.b64encode(buf.getvalue()).decode("ascii")

    result = {
        "request_id": request_id or new_request_id(),
        "image_id": new_image_id(),
        "image_width": loaded.width,
        "image_height": loaded.height,
        "model_version": detector.model_version,
        "detections": det_dicts,
        "inference_time_ms": round(infer_ms, 2),
        "total_time_ms": 0.0,  # 下面回填，保持字段顺序稳定
        "warnings": loaded.warnings,
        "visualization_base64": visualization_base64,
    }
    result["total_time_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)

    # 难例触发捕获与落盘（设计文档 V1.2 5.5，一期）；失败不影响接口响应
    if settings.hard_example_capture:
        try:
            reasons = detect_reasons(detections, catalog)
            if reasons:
                save_hard_example(settings, loaded.image, result, reasons)
        except Exception as exc:
            logger.warning("难例捕获异常（不影响接口响应）: %s", exc)

    return result


def ok(data) -> dict:
    return {"code": 0, "message": "success", "data": data}
