"""部件-箱体几何关联规则测试（设计文档 V1.2 4.5）。"""
from __future__ import annotations

import pytest

from app.services.association import (
    assign_suitcase_ids,
    box_iou,
    point_box_distance,
    point_inside,
)
from app.services.detector import RawDetection
from app.utils.classes import load_class_catalog


@pytest.fixture(scope="module")
def catalog():
    """模块级加载真实类别表（configs/classes.yaml），用例按业务名解析 class id。"""
    return load_class_catalog("configs/classes.yaml")


def _det(class_id, conf, bbox, suitcase_id=0):
    """快捷构造 RawDetection；suitcase_id 默认 0（关联前的初值）。"""
    return RawDetection(class_id=class_id, confidence=conf, bbox=bbox, suitcase_id=suitcase_id)


class TestGeometryHelpers:
    """关联规则的几何原语：IoU、点包含、点到框距离。"""

    def test_box_iou(self):
        """完全重合=1、不相交=0、半错位重叠=5/15 三种基准值。"""
        assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
        assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
        assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(5 / 15)

    def test_point_helpers(self):
        """点包含内外判定、框内点距离为 0、框外点距离为到最近边的欧氏距离。"""
        assert point_inside(5, 5, (0, 0, 10, 10))
        assert not point_inside(15, 5, (0, 0, 10, 10))
        assert point_box_distance(5, 5, (0, 0, 10, 10)) == 0.0
        assert point_box_distance(13, 5, (0, 0, 10, 10)) == pytest.approx(3.0)


class TestAssociationRules:
    """V1.2 4.5 关联规则各裁决分支：主体过滤、唯一包含、交集 IoU/平局、离散兜底与编号稳定性。"""

    def test_rule1_no_qualified_body(self, catalog):
        """主体置信 0.3 低于 0.5 门槛 -> 无合格主体：部件与未达标主体全部 -1，不强行归属。"""
        body = _det(catalog.by_name("suitcase_body").id, 0.3, (0, 0, 100, 100))
        wheel = _det(catalog.by_name("suitcase_wheel").id, 0.9, (10, 10, 20, 20))
        assign_suitcase_ids([body, wheel], catalog.by_name("suitcase_body").id)
        assert wheel.suitcase_id == -1
        assert body.suitcase_id == -1  # 未达标主体归属未知

    def test_rule2_unique_containment_and_numbering(self, catalog):
        """两箱各含一轮 -> 唯一包含各自归属；编号按左上角 x 从左到右，与检出顺序无关。"""
        body_id = catalog.by_name("suitcase_body").id
        wheel_id = catalog.by_name("suitcase_wheel").id
        # 两个箱体，右边的 x 更大但先出现：编号必须按 x 排序（规则 5）
        body_r = _det(body_id, 0.9, (500, 0, 600, 100))
        body_l = _det(body_id, 0.9, (0, 0, 100, 100))
        wheel_in_l = _det(wheel_id, 0.8, (40, 40, 60, 60))
        wheel_in_r = _det(wheel_id, 0.8, (540, 40, 560, 60))
        assign_suitcase_ids([body_r, body_l, wheel_in_l, wheel_in_r], body_id)
        assert body_l.suitcase_id == 1 and body_r.suitcase_id == 2
        assert wheel_in_l.suitcase_id == 1 and wheel_in_r.suitcase_id == 2

    def test_rule3_intersection_iou_then_tie(self, catalog):
        """中心落在两箱交集：非平局取 IoU 更大者；对称平局不抛错、归属两箱之一（再按边缘距离/编号裁决）。"""
        body_id = catalog.by_name("suitcase_body").id
        wheel_id = catalog.by_name("suitcase_wheel").id
        # 两个重叠箱体，部件中心落在交集内，与左侧箱体重叠更大
        body_a = _det(body_id, 0.9, (0, 0, 100, 100))
        body_b = _det(body_id, 0.9, (60, 0, 160, 100))
        part = _det(wheel_id, 0.8, (20, 40, 70, 60))  # 中心 (45,50) 在两者内
        assign_suitcase_ids([body_a, body_b, part], body_id)
        assert part.suitcase_id == body_a.suitcase_id  # IoU 更大者

        # 平局场景：部件与两箱 IoU 接近，取边缘距离最近的箱体
        body_c = _det(body_id, 0.9, (0, 0, 100, 100))
        body_d = _det(body_id, 0.9, (0, 60, 100, 160))
        part2 = _det(wheel_id, 0.8, (40, 70, 60, 90))  # 中心 (50,80)
        assign_suitcase_ids([body_c, body_d, part2], body_id)
        # 两箱 IoU 相同（对称），取边缘更近者：part2 在两者内距离均为 0，取编号较小者
        assert part2.suitcase_id in (body_c.suitcase_id, body_d.suitcase_id)

    def test_rule4_outside_fallback(self, catalog):
        """中心在箱体外但框相交（行李标签挂边缘）-> IoU 兑底归属；完全不相交 IoU=0 -> -1。"""
        body_id = catalog.by_name("suitcase_body").id
        tag_id = catalog.by_name("luggage_tag").id
        body = _det(body_id, 0.9, (0, 0, 100, 100))
        # 中心在箱体外但框与箱体相交（标签挂在箱体边缘）
        tag = _det(tag_id, 0.8, (90, 40, 150, 60))
        assign_suitcase_ids([body, tag], body_id)
        assert tag.suitcase_id == 1

        # 完全不相交：IoU 全 0 -> -1
        far = _det(tag_id, 0.8, (500, 500, 600, 600))
        assign_suitcase_ids([body, far], body_id)
        assert far.suitcase_id == -1

    def test_non_part_classes_not_associated(self, catalog):
        """行李框及 9 类整箱标签不参与部件归属（V1.6 4.5 / V1.7）：包住箱体也固定 -1。

        若按普通部件走包含裁决，托盘中心落在箱体内会被判给其内部箱体，
        语义颠倒（托盘是容器不是箱体部件）；整箱/包裹标签（含并入的 backpack）是整体描述而非部件。
        """
        from app.services.association import NON_PART_CLASS_NAMES

        body_id = catalog.by_name("suitcase_body").id
        tray_id = catalog.by_name("luggage_tray").id
        backpack_id = catalog.by_name("backpack").id
        wheel_id = catalog.by_name("suitcase_wheel").id
        label_ids = {c.id for c in catalog.classes if c.label_id is not None}
        assert backpack_id == 6 and backpack_id in label_ids  # backpack 并入标签分类
        non_part = frozenset(
            c.id
            for c in catalog.classes
            if c.name in NON_PART_CLASS_NAMES or c.label_id is not None
        )
        assert non_part == {tray_id} | label_ids

        body = _det(body_id, 0.9, (20, 20, 80, 80))
        tray = _det(tray_id, 0.95, (0, 0, 100, 100))  # 托盘包住箱体
        backpack = _det(backpack_id, 0.85, (120, 120, 180, 180))  # 独立在箱体外
        suitcase_label = _det(catalog.by_name("suitcase").id, 0.9, (15, 15, 85, 85))  # 与箱体重叠
        wheel = _det(wheel_id, 0.8, (40, 40, 60, 60))
        assign_suitcase_ids(
            [body, tray, backpack, suitcase_label, wheel], body_id, non_part
        )

        assert wheel.suitcase_id == 1  # 真部件正常归属
        assert tray.suitcase_id == -1
        assert backpack.suitcase_id == -1
        assert suitcase_label.suitcase_id == -1

    def test_default_off_keeps_zero(self):
        """未启用关联时流水线不调用 assign，suitcase_id 保持 0：这里验证 RawDetection 的默认值。"""
        # 未启用关联时流水线不调用 assign，suitcase_id 保持 0 —— 由 run_inference 保证，
        # 这里验证 RawDetection 默认值
        d = RawDetection(class_id=0, confidence=0.9, bbox=(0, 0, 1, 1))
        assert d.suitcase_id == 0
