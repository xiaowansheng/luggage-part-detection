"""难例触发捕获与落盘测试（设计文档 V1.2 5.5，一期）。"""
from __future__ import annotations

import json

import pytest
from PIL import Image

from app.config import Settings
from app.services.detector import RawDetection
from app.services.hard_examples import detect_reasons, save_hard_example
from app.utils.classes import load_class_catalog
from tests.conftest import build_client, make_suitcase_image


@pytest.fixture(scope="module")
def catalog():
    """模块级加载一次真实类别表（configs/classes.yaml），触发器按业务名解析 class id。"""
    return load_class_catalog("configs/classes.yaml")


def ids(catalog):
    """类别表转 {名字: id}，便于用例按业务名构造 RawDetection。"""
    return {c.name: c.id for c in catalog.classes}


class TestDetectReasons:
    """三类难例触发器：低置信窗口、把手重叠冲突、轮数超限，以及正常检测不触发。"""

    def test_low_confidence(self, catalog):
        """0.35 落在默认低置信窗口 [0.30, 0.50) -> 记 low_confidence，classes 收集命中类别。"""
        dets = [RawDetection(ids(catalog)["suitcase_wheel"], 0.35, (0, 0, 10, 10))]
        reasons = detect_reasons(dets, catalog)
        assert len(reasons) == 1
        assert reasons[0].label == "low_confidence"
        assert reasons[0].classes == ("suitcase_wheel",)

    def test_low_confidence_collects_classes(self, catalog):
        """两个类别的低置信检测合并为一条原因，classes 按字母序（决定二级桶名）。"""
        m = ids(catalog)
        dets = [
            RawDetection(m["suitcase_wheel"], 0.35, (0, 0, 10, 10)),
            RawDetection(m["luggage_tag"], 0.45, (20, 20, 30, 30)),
        ]
        reasons = detect_reasons(dets, catalog)
        assert reasons[0].classes == ("luggage_tag", "suitcase_wheel")  # 按字母序

    def test_boundary_excluded(self, catalog):
        """窗口左闭右开：0.2999 低于下限、0.50 恰为上界（不含），两个边界都不触发。"""
        m = ids(catalog)
        dets = [
            RawDetection(m["suitcase_wheel"], 0.2999, (0, 0, 10, 10)),
            RawDetection(m["suitcase_wheel"], 0.50, (20, 20, 30, 30)),
        ]
        assert detect_reasons(dets, catalog) == []

    def test_handle_overlap_conflict(self, catalog):
        """固定/伸缩把手框 IoU>0.8（同一把手位两类互斥）-> structural_conflict:handle_overlap。"""
        m = ids(catalog)
        dets = [
            RawDetection(m["fixed_handle"], 0.9, (0, 0, 100, 20)),
            RawDetection(m["telescopic_handle"], 0.9, (2, 0, 102, 20)),  # IoU>0.8
        ]
        reasons = detect_reasons(dets, catalog)
        assert reasons[0].label == "structural_conflict:handle_overlap"
        assert reasons[0].classes == ("fixed_handle", "telescopic_handle")

    def test_wheel_count_conflict(self, catalog):
        """单个箱体内 9 个轮子（上限 8）-> structural_conflict:wheel_count，classes 只记轮子。"""
        m = ids(catalog)
        dets = [RawDetection(m["suitcase_body"], 0.9, (0, 0, 1000, 1000))]
        for i in range(9):  # 9 > 8
            dets.append(RawDetection(m["suitcase_wheel"], 0.9, (50 + i * 100, 500, 90 + i * 100, 540)))
        reasons = detect_reasons(dets, catalog)
        assert reasons[0].label == "structural_conflict:wheel_count"
        assert reasons[0].classes == ("suitcase_wheel",)

    def test_eight_wheels_ok(self, catalog):
        """8 个轮子恰在上限内 -> 不触发：判定条件是「超过」而非「达到」。"""
        m = ids(catalog)
        dets = [RawDetection(m["suitcase_body"], 0.9, (0, 0, 1000, 1000))]
        for i in range(8):
            dets.append(RawDetection(m["suitcase_wheel"], 0.9, (50 + i * 100, 500, 90 + i * 100, 540)))
        assert detect_reasons(dets, catalog) == []

    def test_normal_detections_no_reason(self, catalog):
        """常规检测（高置信、提手与伸缩把手仅低重叠）-> 空原因列表，正常图不入难例库。"""
        m = ids(catalog)
        dets = [
            RawDetection(m["suitcase_body"], 0.95, (0, 0, 500, 500)),
            RawDetection(m["suitcase_wheel"], 0.9, (50, 450, 90, 490)),
            RawDetection(m["fixed_handle"], 0.88, (200, 0, 300, 30)),
            RawDetection(m["telescopic_handle"], 0.85, (230, 30, 270, 200)),  # 与提手 IoU 低
        ]
        assert detect_reasons(dets, catalog) == []

    def test_window_adapts_to_threshold(self, catalog):
        """低置信窗口下限随推理阈值抬升；阈值 ≥ 0.5 时窗口停用。"""
        m = ids(catalog)
        dets = [RawDetection(m["suitcase_wheel"], 0.42, (0, 0, 10, 10))]
        # conf_threshold=0.35 -> 窗口 [0.35, 0.50)，0.42 命中
        assert detect_reasons(dets, catalog, low_conf=(0.35, 0.50))[0].label == "low_confidence"
        # conf_threshold=0.45 -> 0.42 低于推理阈值本就不会输出，不再触发
        assert detect_reasons(dets, catalog, low_conf=(0.45, 0.50)) == []
        # 阈值 ≥ 0.50：窗口停用（None）
        assert detect_reasons(dets, catalog, low_conf=None) == []
        # 结构冲突触发器不受窗口影响
        overlap = [
            RawDetection(m["fixed_handle"], 0.9, (0, 0, 100, 20)),
            RawDetection(m["telescopic_handle"], 0.9, (2, 0, 102, 20)),
        ]
        assert (
            detect_reasons(overlap, catalog, low_conf=None)[0].label
            == "structural_conflict:handle_overlap"
        )


class TestSaveHardExample:
    """难例落盘：<原因>/<类别> 两级分桶目录、JSON 元数据与同名 jpg 配对、无原因不落盘。"""

    def test_save_buckets_by_reason_and_class(self, tmp_path):
        """直接调 save_hard_example：校验两级桶目录名、meta.json 字段（request_id/reasons）与同名 jpg。"""
        from app.services.hard_examples import HardExampleReason

        settings = Settings(hard_example_dir=str(tmp_path / "hard"))
        result = {
            "request_id": "req-t1",
            "image_id": "img-t1",
            "model_version": "v-test",
            "detections": [],
            "inference_time_ms": 1.0,
        }
        out = save_hard_example(
            settings,
            Image.new("RGB", (32, 32)),
            result,
            [HardExampleReason("low_confidence", "low_confidence", ("suitcase_wheel",))],
        )
        assert out is not None and out.exists()
        # 两级分桶：原因 / 类别（设计文档 5.5：按触发原因与类别分桶）
        assert out.parent.name == "suitcase_wheel"
        assert out.parent.parent.name == "low_confidence"
        meta = json.loads(out.read_text(encoding="utf-8"))
        assert meta["request_id"] == "req-t1"
        assert meta["reasons"] == [{"label": "low_confidence", "classes": ["suitcase_wheel"]}]
        assert out.with_suffix(".jpg").exists()

    def test_no_reason_no_save(self, tmp_path):
        """空原因列表返回 None 且不建目录：旁路能力不产生垃圾文件。"""
        settings = Settings(hard_example_dir=str(tmp_path))
        assert save_hard_example(settings, Image.new("RGB", (4, 4)), {}, []) is None
        assert not (tmp_path / "hard").exists()


class TestPipelineIntegration:
    """API 全链路：低置信窗口随 conf_threshold 自适应，触发后经 /api/v1/detect 真实落盘。"""

    def test_pipeline_window_follows_conf_threshold(self, monkeypatch, tmp_path):
        """conf_threshold ≥ 0.5 时低置信窗口停用：注入 0.42 的检测不再落盘。"""
        c, app = build_client(
            monkeypatch,
            hard_example_capture="true",
            hard_example_dir=str(tmp_path / "hard"),
            conf_threshold="0.55",
        )
        detector = app.state.detector
        catalog = app.state.catalog
        orig = detector.detect

        def detect_with_low_conf(image):
            dets, ms = orig(image)
            dets.append(RawDetection(catalog.by_name("suitcase_wheel").id, 0.42, (10, 10, 40, 40)))
            return dets, ms

        detector.detect = detect_with_low_conf
        with c:
            r = c.post(
                "/api/v1/detect",
                files=[("file", ("a.jpg", make_suitcase_image(320, 240), "image/jpeg"))],
            )
            assert r.status_code == 200
        # 阈值 0.55 >= 0.50：窗口为空，注入的 0.42 检测不触发难例落盘
        assert not list((tmp_path / "hard").rglob("*.json"))

    def test_api_writes_hard_example_when_triggered(self, monkeypatch, tmp_path):
        """mock 检测结果置信度都 >0.5，注入一个 0.4 的检测验证落盘链路。"""
        c, app = build_client(
            monkeypatch,
            hard_example_capture="true",
            hard_example_dir=str(tmp_path / "hard"),
        )
        detector = app.state.detector
        catalog = app.state.catalog
        orig = detector.detect

        def detect_with_low_conf(image):
            dets, ms = orig(image)
            dets.append(RawDetection(catalog.by_name("suitcase_wheel").id, 0.42, (10, 10, 40, 40)))
            return dets, ms

        detector.detect = detect_with_low_conf
        with c:
            r = c.post(
                "/api/v1/detect",
                files=[("file", ("a.jpg", make_suitcase_image(320, 240), "image/jpeg"))],
            )
            assert r.status_code == 200
        files = list((tmp_path / "hard").rglob("*.json"))
        assert len(files) == 1
        assert files[0].parent.name == "suitcase_wheel"  # 二级桶为触发类别
        assert files[0].parent.parent.name == "low_confidence"
        meta = json.loads(files[0].read_text(encoding="utf-8"))
        assert "low_confidence" in meta["reasons"][0]["label"]
        assert files[0].with_suffix(".jpg").exists()
