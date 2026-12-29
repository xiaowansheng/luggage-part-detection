"""部件-箱体几何关联（设计文档 V1.2 4.5 关联后处理规则）。

第二版能力，规则先行实现；通过 SUITCASE_ASSOCIATE=true 启用，
未启用时所有检测结果 suitcase_id 保持 0（第一版默认值）。

取值约定：0 = 未启用关联；-1 = 无法判定归属；1~N = 按 x 坐标从左到右
排序的第 N 个 suitcase_body 实例。

规则（纯几何、可解释、不强行猜测）：
1. 主体过滤：仅置信度 >= 0.5 的 suitcase_body 参与关联；无合格主体时部件全部 -1。
2. 唯一包含：部件框中心点落在且仅落在一个箱体框内，归属该箱。
3. 交集裁决：中心落在多个箱体交集内，取 IoU 最大者；差值 < 0.05 平局时
   取箱体框边缘距部件中心最近者。
4. 离散兜底：中心不在任何箱体内，取 IoU 最大者；全部为 0 时 -1。
5. 编号：箱体按左上角 x 从左到右编号 1~N，保证同图多次请求编号稳定。
"""
from __future__ import annotations

from typing import Protocol, Sequence

BODY_CONF_MIN = 0.5  # 规则 1：参与关联的主体最低置信度（未达标主体不编号、部件全部 -1）
IOU_TIE_MARGIN = 0.05  # 规则 3：IoU 差值小于该裕度视为平局，改用「边缘最近」裁决

# 不参与部件归属的类别（设计文档 V1.6 4.5：行李框与背包是容器/独立物，
# 不参与关联编号——托盘包住箱体不等于托盘属于箱体）。关联启用时它们固定 -1。
# V1.7 起 backpack 同时属于整箱/包裹标签（label_id 1），其余 8 类标签（id 7~14）
# 在 pipeline 按类别表 label_id 判定，同样固定 -1；这里保留非标签部件/载体类清单。
NON_PART_CLASS_NAMES = frozenset({"luggage_tray", "backpack"})


class _DetectionLike(Protocol):
    """关联处理所需的最小检测字段协议（鸭子类型，不与具体检测数据类耦合）。"""

    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float]
    suitcase_id: int


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个 xyxy 框的 IoU。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    if inter <= 0:
        return 0.0
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def center(bbox: Sequence[float]) -> tuple[float, float]:
    """xyxy 框的中心点坐标。"""
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def point_inside(cx: float, cy: float, box: Sequence[float]) -> bool:
    """点是否落在 xyxy 框内（含边界）。"""
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def point_box_distance(cx: float, cy: float, box: Sequence[float]) -> float:
    """中心点到矩形的最小距离（在框内为 0）。"""
    dx = max(box[0] - cx, 0.0, cx - box[2])
    dy = max(box[1] - cy, 0.0, cy - box[3])
    return (dx * dx + dy * dy) ** 0.5


def assign_suitcase_ids(
    detections: list[_DetectionLike],
    body_class_id: int,
    non_part_class_ids: frozenset[int] | set[int] = frozenset(),
) -> None:
    """按 4.5 规则就地填充每个检测的 suitcase_id。

    non_part_class_ids：不参与部件归属的类别 id（见 NON_PART_CLASS_NAMES，
    由调用方从类别表解析）。这些检测的 suitcase_id 固定 -1（不适用），
    不进入包含/交集裁决——否则托盘中心落在箱体内会被判给其内部箱体，
    语义颠倒。
    """
    bodies = [d for d in detections if d.class_id == body_class_id]
    parts = [
        d
        for d in detections
        if d.class_id != body_class_id and d.class_id not in non_part_class_ids
    ]

    # 容器/独立物不参与关联，固定 -1（关联启用时的「不适用」语义）
    for d in detections:
        if d.class_id in non_part_class_ids:
            d.suitcase_id = -1

    qualified = sorted(
        (d for d in bodies if d.confidence >= BODY_CONF_MIN),
        key=lambda d: d.bbox[0],  # 规则 5：按 x 从左到右编号，保证稳定
    )
    for i, body in enumerate(qualified, start=1):
        body.suitcase_id = i
    for body in bodies:
        if body.suitcase_id == 0:  # 未达标主体：不参与关联，归属未知
            body.suitcase_id = -1

    if not qualified:  # 规则 1：无合格主体
        for part in parts:
            part.suitcase_id = -1
        return

    for part in parts:
        cx, cy = center(part.bbox)
        containing = [b for b in qualified if point_inside(cx, cy, b.bbox)]
        if len(containing) == 1:
            part.suitcase_id = containing[0].suitcase_id  # 规则 2：唯一包含
            continue
        if len(containing) > 1:
            # 规则 3：交集裁决，IoU 最大；差值 < 0.05 平局取边缘最近
            ranked = sorted(containing, key=lambda b: -box_iou(part.bbox, b.bbox))
            best, second = ranked[0], ranked[1]
            if box_iou(part.bbox, best.bbox) - box_iou(part.bbox, second.bbox) < IOU_TIE_MARGIN:
                part.suitcase_id = min(
                    ranked,
                    key=lambda b: (point_box_distance(cx, cy, b.bbox), b.suitcase_id),
                ).suitcase_id
            else:
                part.suitcase_id = best.suitcase_id
            continue
        # 规则 4：离散兜底，IoU 最大；全为 0 则 -1
        ranked = sorted(qualified, key=lambda b: -box_iou(part.bbox, b.bbox))
        part.suitcase_id = ranked[0].suitcase_id if box_iou(part.bbox, ranked[0].bbox) > 0 else -1
