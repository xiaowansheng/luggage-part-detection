"""单图推理流水线与启动期预热（设计文档 7.3 推理处理流程、7.2 性能口径）。

与 detector.py 的分工：detector.py 负责「检测后端」——ultralytics / onnx /
mock 三种实现、两阶段包装与权重解析；本模块拿到检测器实例后，编排横切
各后端的完整链路，只依赖 BaseDetector 约定的 detect() 接口，不感知具体后端：

- run_inference：图片校验解码 -> 预处理+推理+后处理 -> 部件关联 -> 可视化
  -> 结构化结果 -> 难例捕获落盘（设计文档 7.3 步骤 1~6 与 V1.2 4.5/5.5 旁路）；
- warmup_detector：启动期 dummy 推理，把 ORT/torch 首跑的一次性成本挪到
  服务启动期（main.py lifespan 调用，失败仅告警不阻断启动）。

「后端实现」与「推理编排」由此拆成两个独立的变化方向：换后端不动流水线，
改流水线不动后端。
"""
from __future__ import annotations

import base64
import io
import logging
import time

from PIL import Image

from app.services.association import (
    NON_PART_CLASS_NAMES,
    assign_suitcase_ids,
)
from app.services.detector import BaseDetector
from app.services.hard_examples import (
    LOW_CONF_RANGE,
    detect_reasons,
    save_hard_example,
)
from app.utils.image import new_image_id, new_request_id, validate_and_load
from app.utils.visualization import DrawItem, draw_detections

logger = logging.getLogger(__name__)


def run_inference(
    detector: BaseDetector,
    image_bytes: bytes,
    *,
    request_id: str | None = None,
    visualize: bool = False,
) -> dict:
    """单图完整流水线：校验 -> 预处理+推理+后处理 -> 结构化结果（设计文档 7.3）。

    耗时口径：inference_time_ms 仅模型前向（ONNX 只计 session.run，Ultralytics
    取库内前向分段计时，两后端可横向比较）；total_time_ms 为服务端处理段耗时
    （校验、解码、预处理、推理、后处理、结果构建与可视化），对应设计文档 7.2
    的延迟口径——请求体读取/Base64 解码与响应校验序列化不计入（网络传输与
    序列化需在客户端/网关侧另测），难例落盘为旁路亦不计入（V1.2 5.5）；因此
    visualize=true/false 的 total_time_ms 不可直接对比（可视化含绘制与 PNG 编码）。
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
    # V1.6 4.5：luggage_tray / backpack 是容器/独立物，不参与归属，固定 -1；
    # V1.7：9 类整箱/包裹标签（label_id 非空，含复用的 backpack）同样不参与归属）
    if settings.associate:
        assign_suitcase_ids(
            detections,
            catalog.by_name("suitcase_body").id,
            non_part_class_ids=frozenset(
                c.id
                for c in catalog.classes
                if c.name in NON_PART_CLASS_NAMES or c.label_id is not None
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
    # max(1, runs)：钳到至少 1 次，防误传 0/负数返回空列表造成「已预热」假象
    for _ in range(max(1, runs)):
        _, ms = detector.detect(dummy)
        durations.append(ms)
    return durations
