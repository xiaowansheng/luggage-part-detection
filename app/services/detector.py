"""检测后端与推理流水线（设计文档 3·推理服务、4·核心算法、7.3·推理处理流程）。

提供三种后端：
- UltralyticsDetector：加载 .pt 权重，训练与基线验证阶段优先（设计文档 8）。
- OnnxDetector：加载 ONNX Runtime，CPU/部署场景；自行实现 letterbox 预处理、
  置信度过滤、NMS 与坐标还原，对应设计文档 7.3 的 1~6 步。同时支持 YOLO26 双头的
  两种导出布局：one-to-many（锚点输出，需 NMS）与 one-to-one（端到端，无 NMS）。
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
from app.services.association import (
    NON_PART_CLASS_NAMES,
    assign_suitcase_ids,
    box_iou,
)
from app.services.hard_examples import (
    LOW_CONF_RANGE,
    detect_reasons,
    save_hard_example,
)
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

# YOLO26 端到端（one-to-one）头每图检测数硬上限：输出张量固定为 (N, 300, 6)
_END2END_MAX_DET = 300


@dataclass
class RawDetection:
    """后端输出的单个原始检测框：流水线内部的中间形态，尚未做关联/序列化。"""

    class_id: int  # classes.yaml 权威 id
    confidence: float  # [0,1]，后端原始置信度
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2，原图像素坐标
    suitcase_id: int = 0  # 部件-箱体关联（设计文档 V1.2 4.5）：0 未启用 / -1 未知 / 1~N 箱体编号


class BaseDetector(ABC):
    """检测后端基类：约定 detect() 接口、info() 元数据与跨后端共用的属性回退。"""

    backend: str = "abstract"  # 后端标识，子类覆盖；写入 /model/info 与日志

    def __init__(self, catalog: ClassCatalog, settings: Settings):
        """保存类别表与全局配置；版本/设备/输入尺寸由子类按模型事实覆盖。"""
        self.catalog = catalog
        self.settings = settings
        self.model_version = settings.model_version

    @abstractmethod
    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        """返回（检测结果列表, 纯推理耗时毫秒）。"""

    def info(self) -> dict:
        """模型元数据快照（/model/info 数据源）：版本、后端、设备、推理尺寸、阈值与类别表。"""
        return {
            "model_version": self.model_version,
            "backend": self.backend,
            "device": self.device_name,
            "inference_image_size": self.imgsz,
            "conf_threshold": self.settings.conf_threshold,
            "iou_threshold": self.settings.iou_threshold,
            "classes": [
                {
                    "id": c.id,
                    "name": c.name,
                    "cn_name": c.cn_name,
                    "first_batch": c.first_batch,
                    "stage": c.stage,
                }
                for c in self.catalog.classes
            ],
            "class_count": len(self.catalog.classes),
        }

    @property
    def device_name(self) -> str:
        """当前设备名：子类在 __init__ 写入 _device，未设置时按 cpu 报告。"""
        return getattr(self, "_device", "cpu")

    @property
    def imgsz(self) -> int:
        """推理输入边长：子类从模型/meta 解析，未设置时回退全局配置。"""
        return getattr(self, "_imgsz", self.settings.inference_image_size)


# ---------------------------------------------------------------------------
# 模型发现与设备解析
# ---------------------------------------------------------------------------

def discover_model_file(
    models_root: str | Path = "models", prefer_onnx: bool = True
) -> Path | None:
    """在 models/<版本>/weights/ 下自动发现可用权重。

    prefer_onnx=True 时每个版本优先 ONNX（部署友好，auto/onnx 后端用）；
    False 时只认 .pt（ultralytics 后端无法加载 ONNX，不能被同目录更新的
    ONNX 抢走）。跨版本仍按修改时间取最新。
    """
    root = resolve_path(models_root)
    if not root.exists():
        return None
    names = (
        ("model.onnx", "best.onnx", "best.pt", "last.pt")
        if prefer_onnx
        else ("best.pt", "last.pt")
    )
    candidates: list[Path] = []
    for weights_dir in sorted(root.glob("*/weights")):
        for name in names:
            p = weights_dir / name
            if p.exists():
                candidates.append(p)
                break
    if not candidates:
        return None
    # 跨版本按修改时间取最新：新训练导出的版本目录自然胜出
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _meta_class_names(raw) -> list[str]:
    """解析 meta.json 的训练侧类别表：正式格式是 [{"id", "name"}] 列表；
    兼容手工写的 {"0": "name"} 字典与纯字符串列表，避免 meta 格式小偏差
    让服务端启动直接崩掉（加载失败比类别映射告警更糟）。"""
    if isinstance(raw, dict):

        def _key(item):
            # 排序键二元组：首位 0/1 让数字键排在字符串键之前，保证顺序确定
            try:
                return (0, int(item[0]))
            except (TypeError, ValueError):
                return (1, str(item[0]))

        return [str(name) for _, name in sorted(raw.items(), key=_key)]
    if not isinstance(raw, (list, tuple)):
        return []
    names: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            names.append(str(item.get("name") or ""))
        else:
            names.append(str(item))
    return names


def _resolve_device(name: str) -> str:
    """解析设备名：显式指定原样返回；auto 按 torch 可用性探测 cuda/cpu。

    torch 未安装或探测失败一律退回 cpu——部署环境可能只装 ONNX Runtime，
    不应因设备探测阻断服务启动。
    """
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
    """Ultralytics .pt 后端：letterbox/NMS/坐标还原全部交给 YOLO 库，本类只做类别映射。"""

    backend = "ultralytics"

    def __init__(self, weights: Path, catalog: ClassCatalog, settings: Settings):
        """加载 .pt 权重并核对类别映射；权重里类别体系之外的类别告警后忽略。"""
        super().__init__(catalog, settings)
        from ultralytics import YOLO  # 延迟导入，服务端可不装训练依赖

        meta = load_meta(weights)  # 训练脚本写入的 meta.json：imgsz/版本名等推理侧事实
        self.model_version = resolve_version(weights, settings.model_version)
        self._imgsz = int(meta.get("imgsz") or settings.inference_image_size)
        self._device = _resolve_device(settings.device)
        self.model = YOLO(str(weights))
        # 检查类别映射：模型类别名 -> 权威类别 id
        self._name_to_id = {c.name: c.id for c in catalog.classes}
        ckpt_names = dict(self.model.names)  # 权重内的训练类别表（模型 id -> 类别名）
        unknown = [n for n in ckpt_names.values() if n not in self._name_to_id]
        if unknown:
            logger.warning("模型中存在类别体系之外的类别，将忽略: %s", unknown)
        logger.info(
            "UltralyticsDetector 已加载 %s (version=%s, imgsz=%d, device=%s)",
            weights, self.model_version, self._imgsz, self._device,
        )

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        """库托管推理：predict() 内部完成 letterbox/NMS，直接输出原图像素坐标。

        耗时口径是 predict() 全程（含库内预处理与 NMS），比 ONNX 后端只计
        session.run 的口径宽，对比两后端延迟时需留意。
        """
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
                continue  # 体系外类别直接丢弃（__init__ 已统一告警，此处不再刷屏）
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
    order = scores.argsort()[::-1]  # 置信度降序贪心：每轮保留最高分框，抑制与其重叠超阈值的框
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
        iou = inter / np.maximum(union, 1e-9)  # 1e-9 防退化框（零面积）除零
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
    # 跨类别合并后统一按置信度降序：NMS 按类别隔离执行，类间无竞争
    keep.sort(key=lambda i: -scores[i])
    return keep[:max_det]


def _looks_end2end(output_shape) -> bool:
    """形状启发式：识别 (N, 300, 6) 端到端输出（YOLO26 one-to-one 头）。

    端到端头每图输出上限 300 个检测、最后一维固定 6（x1,y1,x2,y2,conf,cls）；
    one-to-many 头是 (N, 4+nc, anchors)，最后一维是锚点数（1,280 输入时 25,600），
    不会与 6 混淆。输出形状是 ONNX 图本身的事实，故作为主判据。
    """
    if len(output_shape) != 3:
        return False
    last, second = output_shape[2], output_shape[1]
    if not isinstance(last, int) or last != 6:
        return False
    return not isinstance(second, int) or 0 < second <= _END2END_MAX_DET


class OnnxDetector(BaseDetector):
    """ONNX Runtime 后端：自行实现 letterbox、解码、置信度过滤、NMS 与坐标还原。

    兼容 YOLO26 双头的两种导出布局：one-to-many（锚点头，需 NMS）与
    one-to-one（端到端头，模型内已去重，不再 NMS），解码分支见 detect()。
    """

    backend = "onnx"

    def __init__(self, weights: Path, catalog: ClassCatalog, settings: Settings):
        """建会话并探测输入尺寸与输出头布局，构建「输出通道 -> 当前类别 id」映射表。"""
        super().__init__(catalog, settings)
        import onnxruntime as ort

        meta = load_meta(weights)
        self.model_version = resolve_version(weights, settings.model_version)
        self._device = _resolve_device(settings.device)
        # CUDA 列首位：ORT 初始化失败会自动落到 CPUExecutionProvider，不抛错
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(weights), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape  # e.g. ['batch',3,1280,1280]
        # 动态导出时 H/W 是符号维度取不到 int，回退 meta.json / 全局配置
        static_hw = [v for v in input_shape[2:4] if isinstance(v, int)]
        self._imgsz = int(static_hw[-1]) if static_hw else int(
            meta.get("imgsz") or settings.inference_image_size
        )

        output_shape = self.session.get_outputs()[0].shape
        # 输出形状是 ONNX 图本身的事实，作为主判据；meta.json 的 onnx.head 只用于核对，
        # 冲突时以形状为准并告警（典型场景：手工替换 ONNX 文件但 meta 未同步）
        self.head_layout = "end2end" if _looks_end2end(output_shape) else "anchor"
        head_hint = str((meta.get("onnx") or {}).get("head") or "")
        meta_head = {"one-to-many": "anchor", "end-to-end": "end2end"}.get(head_hint, "")
        if meta_head and meta_head != self.head_layout:
            logger.warning(
                "meta.json 记录导出头为 %s，但模型输出 %s 实际为 %s，按实际形状解码",
                head_hint, list(output_shape), self.head_layout,
            )

        if self.head_layout == "end2end":
            # 端到端头 6 列里没有类别通道，类别数只能由类别体系决定
            self.num_classes = len(catalog.classes)
            nc_model = len(meta.get("classes") or []) or len(catalog.classes)
            logger.info(
                "OnnxDetector 检测到端到端（无 NMS）输出 %s，类别数取类别体系 %d",
                list(output_shape), self.num_classes,
            )
        else:
            # 锚点头：通道数 = 4 + 类别数（动态 batch 时为符号维度，回退类别体系）
            num_channels = output_shape[1] if len(output_shape) in (2, 3) else None
            if isinstance(num_channels, int) and num_channels > 4:
                nc_model = num_channels - 4
            else:
                nc_model = len(catalog.classes)
            if nc_model != len(catalog.classes):
                logger.warning(
                    "ONNX 输出类别数 %d 与类别体系 %d 不一致，按输出通道数截断/忽略；"
                    "若刚调整过 classes.yaml，请用新类别体系重训并重新导出——"
                    "旧权重的类别通道会错位，截断解码得到的是错误类别",
                    nc_model, len(catalog.classes),
                )
            self.num_classes = min(nc_model, len(catalog.classes))

        # 输出通道 -> 当前类别体系 id 的映射表（-1 = 丢弃）。
        # ONNX 输出按训练时的类别顺序排列，只按通道序号对齐 classes.yaml 时，
        # 同数量的重排/改名会静默错标全部输出；meta.json 的 classes 是训练侧
        # 权威类别表（train.py 写入），按名称映射到当前体系。meta 缺失或
        # 格式不可用时（手工构造/第三方导出）退化为序号对齐——这是最好的近似。
        meta_classes = meta.get("classes") or []
        id_by_name = {c.name: c.id for c in catalog.classes}
        train_names = _meta_class_names(meta_classes) if meta_classes else []
        if train_names:
            lut = [id_by_name.get(n, -1) for n in train_names[:nc_model]]
            if len(train_names) < nc_model:
                lut += [-1] * (nc_model - len(train_names))
            unknown = sorted({n for n in train_names[:nc_model] if n not in id_by_name})
            if unknown:
                logger.warning(
                    "权重(训练侧)类别不在当前类别体系中，对应输出已丢弃: %s", unknown
                )
        else:
            lut = [i if i < len(catalog.classes) else -1 for i in range(nc_model)]
        self._channel_lut = np.asarray(lut, dtype=np.int64)
        logger.info(
            "OnnxDetector 已加载 %s (version=%s, imgsz=%d, device=%s, head=%s)",
            weights, self.model_version, self._imgsz, self._device, self.head_layout,
        )

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        """单图推理：letterbox -> 归一化 -> session.run -> 按 head 布局分支解码。

        anchor（one-to-many）走 argmax + 置信度过滤 + 多类 NMS；
        end2end（one-to-one）输出已是最终检测，直接解码还原（_decode_end2end）。
        """
        lb: LetterboxResult = letterbox(image, self._imgsz)
        # HWC RGB uint8 -> NCHW float32 /255
        tensor = lb.image.astype(np.float32) / 255.0
        tensor = tensor.transpose(2, 0, 1)[None, ...]

        # 耗时口径（schemas/detection.py：纯模型推理）：只计 session.run，
        # 不含 letterbox/张量构建等预处理
        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: tensor})
        preds = outputs[0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self.head_layout == "end2end":
            return self._decode_end2end(preds, lb, image), elapsed_ms

        if preds.ndim == 3:  # (1, 4+nc, N) -> (N, 4+nc)
            preds = preds[0].T
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4 : 4 + self.num_classes]
        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores.max(axis=1)

        # 置信度过滤先于 NMS：先压掉低分候选，O(n^2) 的 NMS 才有实际意义
        mask = confidences >= self.settings.conf_threshold
        # 通道序号 -> 当前类别体系 id（未知通道丢弃，不进入 NMS）
        if len(self._channel_lut):
            safe_ids = self._channel_lut[
                np.clip(class_ids, 0, len(self._channel_lut) - 1)
            ]
        else:
            safe_ids = np.full_like(class_ids, -1)
        mask &= safe_ids >= 0
        if not mask.any():
            return [], elapsed_ms

        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = safe_ids[mask]

        # 中心点 xywh -> 角点 xyxy（letterbox 输入空间）
        cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        boxes_xyxy = np.stack(
            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1
        ).astype(np.float32)

        # NMS 在缩放空间做即可：等比缩放不改变框间 IoU，还原只需做一次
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

    def _decode_end2end(
        self, preds: np.ndarray, lb: LetterboxResult, image: Image.Image
    ) -> list[RawDetection]:
        """端到端头解码：输出已是最终检测 (N, 300, 6)，不再执行 NMS。

        列为 [x1, y1, x2, y2, conf, cls]，坐标为 letterbox 输入空间像素，
        仍需按填充/缩放还原到原图。未使用槽位置信度为 0，由阈值过滤掉。
        """
        if preds.ndim == 3:
            preds = preds[0]
        if preds.size == 0:
            return []

        confidences = preds[:, 4]
        raw_ids = preds[:, 5].astype(np.int64)
        mask = confidences >= self.settings.conf_threshold
        # 模型内部类别 id -> 当前类别体系 id（meta 缺失时为序号对齐）；
        # 越界/未知通道直接丢弃，避免下游按类别名索引失败
        in_range = (raw_ids >= 0) & (raw_ids < len(self._channel_lut))
        if len(self._channel_lut):
            looked_up = self._channel_lut[
                np.clip(raw_ids, 0, len(self._channel_lut) - 1)
            ]
        else:
            looked_up = np.full_like(raw_ids, -1)
        mapped_ids = np.where(in_range, looked_up, -1)
        mask &= mapped_ids >= 0
        if not mask.any():
            return []

        order = np.argsort(-confidences[mask])
        boxes = preds[mask, :4].astype(np.float32)[order]
        confidences = confidences[mask][order]
        class_ids = mapped_ids[mask][order]

        boxes_orig = restore_boxes(boxes, lb, image.size[0], image.size[1])
        detections = [
            RawDetection(
                class_id=int(c),
                confidence=float(s),
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
            )
            for c, s, b in zip(class_ids, confidences, boxes_orig)
        ]
        if len(detections) >= _END2END_MAX_DET:
            logger.warning(
                "端到端头检测数达到 %d 上限，可能有目标被截断（两阶段裁剪场景需留意）",
                _END2END_MAX_DET,
            )
        return detections


# ---------------------------------------------------------------------------
# Mock 后端（无权重时的开发联调假检测）
# ---------------------------------------------------------------------------

class MockDetector(BaseDetector):
    """基于图片哈希的确定性假检测：同图同结果，不依赖任何模型文件。"""

    backend = "mock"

    def __init__(self, catalog: ClassCatalog, settings: Settings):
        """无权重占位初始化：版本名回退 mock 专用值，设备/尺寸直接取配置。"""
        super().__init__(catalog, settings)
        self.model_version = settings.model_version or "suitcase-parts-mock-v0"
        self._device = "mock"
        self._imgsz = settings.inference_image_size
        logger.warning("使用 mock 后端（未找到模型文件或显式指定 mock），检测结果不可用于业务")

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        """以 64x64 缩略图哈希播种伪随机数，生成几何自洽的固定布局假检测。

        同图同结果、跨进程可复现，供接口联调与测试；耗时为模拟值，
        不代表真实推理性能。
        """
        t0 = time.perf_counter()
        w, h = image.size
        thumb = image.resize((64, 64))
        seed = int(sha256(thumb.tobytes()).hexdigest()[:16], 16)  # 哈希播种：同图同随机序列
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

        # V1.6 类别体系 7 类，mock 输出与该表一致（不含历史储备类别）
        body_x1, body_y1 = jitter(0.25, 0.03), jitter(0.16, 0.03)
        body_x2, body_y2 = jitter(0.75, 0.03), jitter(0.84, 0.04)
        detections = [box(body_x1, body_y1, body_x2, body_y2, "suitcase_body")]

        cx = (body_x1 + body_x2) / 2
        detections.append(box(cx - 0.025, 0.02, cx + 0.025, body_y1 + 0.12, "telescopic_handle"))
        detections.append(box(cx - 0.07, body_y1 - 0.02, cx + 0.07, body_y1 + 0.04, "fixed_handle"))

        n_wheels = 2 + rng.randrange(3)  # 轮数 2~4，覆盖常见行李箱配置
        for i in range(n_wheels):
            fx = 0.25 + (0.5 / max(n_wheels - 1, 1)) * i if n_wheels > 1 else 0.5  # 轮子沿箱底均匀分布，n=1 时居中
            fx = jitter(fx, 0.02)
            r = rng.uniform(0.028, 0.042)
            detections.append(
                box(fx - r, body_y2 - r * 0.4, fx + r, body_y2 + r * 1.6, "suitcase_wheel")
            )

        if rng.random() < 0.6:
            tx = jitter(0.66, 0.04)
            ty = jitter(0.42, 0.05)
            detections.append(box(tx, ty, tx + 0.06, ty + 0.09, "luggage_tag"))

        # 行李托盘（V1.6）：插在数组首部，绘制时垫在最底层；坐标生成放在既有框之后，
        # 避免改动原有随机序列（既有关联类测试依赖 mock 的固定几何布局）
        tray_x1, tray_y1 = jitter(0.13, 0.02), jitter(0.06, 0.02)
        tray_x2, tray_y2 = jitter(0.87, 0.02), jitter(0.94, 0.03)
        detections.insert(0, box(tray_x1, tray_y1, tray_x2, tray_y2, "luggage_tray"))

        # 背包（软包，V1.6）：落在托盘内右下角，与箱体并排
        bx1, by1 = jitter(0.72, 0.02), jitter(0.58, 0.03)
        detections.append(box(bx1, by1, bx1 + 0.13, by1 + 0.27, "backpack"))

        elapsed = (time.perf_counter() - t0) * 1000.0
        return detections, round(max(elapsed, 0.05) + rng.random() * 1.5, 2)


# ---------------------------------------------------------------------------
# 两阶段裁剪检测（设计文档 V1.3 4.4）
# ---------------------------------------------------------------------------

def same_class_nms(
    detections: list[RawDetection], iou_threshold: float
) -> list[RawDetection]:
    """同类目标之间的去重（V1.3 4.4：逆映射回原图后仅对同类做 NMS）。

    用于两阶段/跨裁剪合并：职责解耦模式下两阶段类别不相交，不会出现同一目标
    被两阶段重复检出；但多个裁剪框的重叠区域可能让二阶段重复检出同一小目标。
    贪心保留高置信度框，O(n^2) 对检测结果规模足够。
    """
    kept: list[RawDetection] = []
    for det in sorted(detections, key=lambda d: -d.confidence):
        if any(
            det.class_id == k.class_id and box_iou(det.bbox, k.bbox) > iou_threshold
            for k in kept
        ):
            continue
        kept.append(det)
    return kept


class TwoStageDetector(BaseDetector):
    """两阶段裁剪检测（设计文档 V1.3 4.4：职责解耦，推荐方案）。

    - 一阶段全图推理，仅保留大目标（stage 1：箱体、拉杆、固定提手、行李框、背包）；
      小目标类别从一阶段输出中过滤。
    - 按 suitcase_body 框外扩 crop_pad_ratio（10%~20%）裁剪后二阶段推理，
      仅保留小目标（stage 2：行李箱轮子、行李标签），坐标按裁剪偏移逆映射回原图。
      裁剪源只有 suitcase_body——行李框与背包不带小目标部件，不作为裁剪源。
    - 二阶段合并结果做同类 NMS 去重（跨裁剪重叠区域的重复检出）。

    两阶段类别集合不相交（职责解耦），因此不需要跨阶段全局 NMS 兜底。
    两阶段模式的端到端耗时随裁剪框数量线性增长（V1.3 7.2：延迟目标为
    单阶段 1,280 基线）。
    """

    backend = "two-stage"

    def __init__(self, inner: BaseDetector, catalog: ClassCatalog, settings: Settings):
        """包装任意后端为两阶段：透传内层元数据，按 stage 把类别拆成两个集合。"""
        super().__init__(catalog, settings)
        self.inner = inner
        self.model_version = inner.model_version
        self.backend = f"two-stage({inner.backend})"
        self._device = inner.device_name
        self._imgsz = inner.imgsz
        self._stage1_ids = frozenset(c.id for c in catalog.classes if c.stage == 1)  # 大目标：仅一阶段全图输出保留
        self._stage2_ids = frozenset(c.id for c in catalog.classes if c.stage == 2)  # 小目标：仅二阶段裁剪输出保留
        self._body_id = catalog.by_name("suitcase_body").id  # 裁剪源只有箱体：行李框/背包不带小目标部件
        logger.info(
            "TwoStageDetector 已启用（内层=%s，外扩比例=%.2f）",
            inner.backend, settings.crop_pad_ratio,
        )

    def detect(self, image: Image.Image) -> tuple[list[RawDetection], float]:
        """两阶段流水线：全图取大目标 -> 按 body 框外扩裁剪取小目标 -> 合并去重。

        返回（两阶段合并后的检测列表, 各次推理纯耗时之和）。
        """
        total_ms = 0.0

        # 阶段一：全图推理，仅保留大目标（stage 1）
        stage1_raw, ms1 = self.inner.detect(image)
        total_ms += ms1
        stage1 = [d for d in stage1_raw if d.class_id in self._stage1_ids]

        # 阶段二：按主体框外扩裁剪，仅保留小目标（stage 2），坐标逆映射回原图
        w, h = image.size
        pad = self.settings.crop_pad_ratio  # 外扩比例（设计口径 10%~20%）：给贴边小目标留上下文
        stage2: list[RawDetection] = []
        for body in (d for d in stage1_raw if d.class_id == self._body_id):
            x1, y1, x2, y2 = body.bbox
            bw, bh = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
            cx1 = max(0, int(round(x1 - bw * pad)))
            cy1 = max(0, int(round(y1 - bh * pad)))
            cx2 = min(w, int(round(x2 + bw * pad)))
            cy2 = min(h, int(round(y2 + bh * pad)))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue  # 裁剪区域过小（退化检测框），跳过
            crop = image.crop((cx1, cy1, cx2, cy2))
            crop_dets, ms2 = self.inner.detect(crop)
            total_ms += ms2
            for d in crop_dets:
                if d.class_id not in self._stage2_ids:
                    continue
                # 逆映射只需平移：crop 是 1:1 像素拷贝，没有缩放
                bx1, by1, bx2, by2 = d.bbox
                stage2.append(
                    RawDetection(
                        class_id=d.class_id,
                        confidence=d.confidence,
                        bbox=(bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1),
                    )
                )

        # 跨裁剪同类去重（V1.3 4.4：逆映射回原图后同类 NMS）
        stage2 = same_class_nms(stage2, self.settings.iou_threshold)
        return stage1 + stage2, total_ms


# ---------------------------------------------------------------------------
# 工厂与推理流水线
# ---------------------------------------------------------------------------

def create_detector(settings: Settings, catalog: ClassCatalog) -> BaseDetector:
    """按 backend 配置发现权重并构造检测器（必要时包两阶段），服务启动期调用。

    backend=auto：显式权重 > models/ 自动发现（优先 ONNX）> 回退 mock；
    backend=ultralytics/onnx：权重缺失或后缀不匹配时抛 FileNotFoundError/
    ValueError（附可操作提示），不静默回退。
    """
    backend = settings.backend
    weights: Path | None = None
    if backend in ("auto", "ultralytics", "onnx"):
        if settings.model_path:
            weights = resolve_path(settings.model_path)
            if not weights.exists():
                raise FileNotFoundError(f"模型文件不存在: {weights}")
        else:
            weights = discover_model_file("models", prefer_onnx=backend != "ultralytics")

    if backend == "mock" or (backend == "auto" and weights is None):
        if backend != "mock":
            logger.warning("auto 后端未发现模型文件，回退到 mock")
        return _maybe_wrap_two_stage(MockDetector(catalog, settings), catalog, settings)

    if weights is None:
        # 显式指定 ultralytics/onnx 但没找到权重：给出可操作的错误而非裸异常
        hint = (
            "请把 best.pt 放入 models/<版本>/weights/ 或设置 SUITCASE_MODEL_PATH"
            if backend == "ultralytics"
            else "请先运行 scripts/export_model.py 导出 ONNX 或设置 SUITCASE_MODEL_PATH"
        )
        raise FileNotFoundError(f"backend={backend} 未找到可用权重：{hint}")

    suffix = weights.suffix.lower()  # auto 按实际后缀选后端：目录里 .pt/.onnx 谁最新用谁
    if backend == "onnx" or (backend == "auto" and suffix == ".onnx"):
        if suffix != ".onnx":
            raise ValueError(
                f"backend=onnx 需要 .onnx 权重，发现的却是 {weights}；"
                "请先运行 scripts/export_model.py 导出，或改用 backend=ultralytics"
            )
        detector: BaseDetector = OnnxDetector(weights, catalog, settings)
    elif suffix != ".pt":
        raise ValueError(
            f"backend=ultralytics 不支持 {suffix or '无后缀'} 权重（{weights}）；"
            "请改用 backend=onnx 或提供 .pt 权重"
        )
    else:
        detector = UltralyticsDetector(weights, catalog, settings)
    return _maybe_wrap_two_stage(detector, catalog, settings)


def _maybe_wrap_two_stage(
    detector: BaseDetector, catalog: ClassCatalog, settings: Settings
) -> BaseDetector:
    """按配置启用两阶段裁剪检测（设计文档 V1.3 4.4，默认关闭）。"""
    if settings.two_stage:
        return TwoStageDetector(detector, catalog, settings)
    return detector


def warmup_detector(detector: BaseDetector, runs: int = 2) -> list[float]:
    """启动期预热：用纯色 dummy 图完整跑 detect()，把「首次推理慢」挪到服务启动期。

    为什么会话建好后首次推理仍慢：InferenceSession 构造只完成图加载与优化，
    ORT 首次 session.run 还要付出一次性成本——内存竞技场（arena）按需扩容、
    算子内核选择/缓存、线程池 spin-up；.pt 后端的 torch 首跑同理。表现为
    服务启动后的第一个请求显著慢于后续请求。走 detect() 整链路预热（而非裸
    session.run），可同时覆盖 letterbox 等预处理路径；两阶段包装器共用同一
    内层会话，一阶段预热即付清二阶段 session.run 的一次性成本（纯灰图通常
    检不出主体、不进裁剪分支——该分支只有廉价的 PIL 裁剪与同一 letterbox
    路径，无额外首跑开销）。

    dummy 图内容不影响预热效果：letterbox 会把任意输入缩放到模型固定输入尺寸
    （ONNX 静态 imgsz），张量形状恒定，首跑要初始化的内存/内核路径完全一致。

    返回每次 run 的耗时毫秒数（detect 内部口径，仅模型推理）；调用方需兜底
    异常（预热失败记日志即可，不阻断服务启动）。
    """
    size = int(detector.settings.inference_image_size)
    # 填充色取 114 灰（YOLO letterbox 惯例填充色），与真实推理输入分布相近
    dummy = Image.new("RGB", (size, size), (114, 114, 114))
    durations: list[float] = []
    # max(1, runs)：铉到至少 1 次，防误传 0/负数返回空列表造成「已预热」假象
    for _ in range(max(1, runs)):
        _, ms = detector.detect(dummy)
        durations.append(ms)
    return durations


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
        max_pixels=settings.max_image_pixels,
    )
    detections, infer_ms = detector.detect(loaded.image)

    # 部件-箱体几何关联（设计文档 V1.2 4.5：默认关闭，开启后 1~N / -1；
    # V1.6 4.5：luggage_tray / backpack 是容器/独立物，不参与归属，固定 -1）
    if settings.associate:
        assign_suitcase_ids(
            detections,
            catalog.by_name("suitcase_body").id,
            non_part_class_ids=frozenset(
                c.id for c in catalog.classes if c.name in NON_PART_CLASS_NAMES
            ),
        )

    # 输出按置信度降序：调用方/前端拿到即有序，无需再排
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
    if visualize:
        # 零检测时也返回叠加图（原图）：调用方不应区分不出「未请求可视化」
        # 与「请求了但没有目标」（schemas/detection.py 的字段描述）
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
    # total 口径包含推理，必须 >= 推理耗时：后端自报耗时可能大于实测（mock 的假耗时、
    # GPU 异步计时偏差），直接相加会出现 total < inference 的自相矛盾指标
    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    result["total_time_ms"] = max(total_ms, result["inference_time_ms"])

    # 难例触发捕获与落盘（设计文档 V1.2 5.5，一期）；失败不影响接口响应
    if settings.hard_example_capture:
        try:
            # 低置信窗口下限取 max(0.30, conf_threshold)：阈值抬高时避免窗口死区，
            # 阈值低于 0.30 时仍保留设计文档 [0.30, 0.50) 的边缘样本口径；
            # 阈值 ≥ 0.50 时窗口为空，停用该触发器
            window_low = max(LOW_CONF_RANGE[0], settings.conf_threshold)
            reasons = detect_reasons(
                detections,
                catalog,
                low_conf=(window_low, LOW_CONF_RANGE[1])
                if window_low < LOW_CONF_RANGE[1]
                else None,
            )
            if reasons:
                save_hard_example(settings, loaded.image, result, reasons)
        except Exception as exc:
            logger.warning("难例捕获异常（不影响接口响应）: %s", exc)

    return result


def ok(data) -> dict:
    """统一成功响应外壳：业务 code=0，data 原样透传。"""
    return {"code": 0, "message": "success", "data": data}
