"""检测后端单元测试：mock 确定性、NMS、ONNX 后处理链路、推理流水线。"""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.services.detector import (
    MockDetector,
    multiclass_nms,
    nms_numpy,
    run_inference,
)
from app.utils.classes import load_class_catalog
from tests.conftest import make_suitcase_image


@pytest.fixture(scope="module")
def catalog():
    return load_class_catalog("configs/classes.yaml")


@pytest.fixture(scope="module")
def settings():
    return Settings(backend="mock")


@pytest.fixture(scope="module")
def mock_detector(catalog, settings):
    return MockDetector(catalog, settings)


class TestMockDetector:
    def test_deterministic(self, mock_detector):
        img = Image.open(__import__("io").BytesIO(make_suitcase_image()))
        d1, ms1 = mock_detector.detect(img)
        d2, ms2 = mock_detector.detect(img)
        assert [(d.class_id, d.confidence, d.bbox) for d in d1] == [
            (d.class_id, d.confidence, d.bbox) for d in d2
        ]
        assert ms1 > 0

    def test_output_validity(self, mock_detector, catalog):
        img = Image.open(__import__("io").BytesIO(make_suitcase_image(320, 240)))
        w, h = img.size
        detections, _ = mock_detector.detect(img)
        assert len(detections) >= 3  # 箱体 + 拉杆 + 轮子
        names = set(catalog.names)
        for d in detections:
            assert 0 <= d.class_id < len(catalog.classes)
            assert catalog.names[d.class_id] in names
            assert 0.0 < d.confidence <= 1.0
            x1, y1, x2, y2 = d.bbox
            assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h

    def test_contains_core_classes(self, mock_detector):
        img = Image.open(__import__("io").BytesIO(make_suitcase_image()))
        detections, _ = mock_detector.detect(img)
        names = {mock_detector.catalog.names[d.class_id] for d in detections}
        assert "suitcase_body" in names
        assert "wheel" in names
        assert "telescopic_handle" in names


class TestNms:
    def test_suppress_overlapping(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms_numpy(boxes, scores, 0.5)
        assert keep == [0, 2]

    def test_keep_all_disjoint(self):
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        assert nms_numpy(boxes, scores, 0.5) == [0, 1]

    def test_multiclass_keeps_cross_class_overlap(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        classes = np.array([0, 1])
        keep = multiclass_nms(boxes, scores, classes, 0.5)
        assert sorted(keep) == [0, 1]

    def test_multiclass_suppress_same_class(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        classes = np.array([3, 3])
        assert multiclass_nms(boxes, scores, classes, 0.5) == [0]

    def test_empty(self):
        assert multiclass_nms(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), 0.5) == []


class TestOnnxPostprocess:
    """用手工构造的假 ONNX 模型验证 OnnxDetector 的完整后处理链路。"""

    def _make_fake_onnx(self, tmp_path, nc: int = 3):
        import onnx
        from onnx import TensorProto, helper

        num_boxes = 3
        # letterbox 目标 64x64；中心点坐标在 64 空间
        # box0: cls0 conf .9；box1: 与 box0 高度重叠同类别 conf .85（应被 NMS 抑制）；
        # box2: cls1 conf .6 独立位置；低置信框不出现（conf 阈值 0.5）
        preds = np.zeros((1, 4 + nc, num_boxes), dtype=np.float32)
        preds[0, :4, 0] = [32, 32, 10, 10]  # cx cy w h
        preds[0, :4, 1] = [33, 33, 10, 10]
        preds[0, :4, 2] = [10, 50, 8, 8]
        preds[0, 4 + 0, 0] = 0.9
        preds[0, 4 + 0, 1] = 0.85
        preds[0, 4 + 1, 2] = 0.6

        out_vi = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, num_boxes])
        in_vi = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
        node = helper.make_node(
            "Constant",
            [],
            ["output0"],
            value=helper.make_tensor(
                "preds", TensorProto.FLOAT, preds.shape, preds.flatten().tolist()
            ),
        )
        graph = helper.make_graph([node], "fake_yolo", [in_vi], [out_vi])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        path = tmp_path / "fake.onnx"
        onnx.save(model, path)
        return path

    def test_detect_end_to_end(self, tmp_path, catalog):
        from app.services.detector import OnnxDetector

        weights = self._make_fake_onnx(tmp_path)
        settings = Settings(backend="onnx", conf_threshold=0.5, iou_threshold=0.5)
        detector = OnnxDetector(weights, catalog, settings)
        assert detector.imgsz == 64

        # 128x96：letterbox 到 64x64 时 scale=0.5，pad_x=0，pad_y=8
        img = Image.new("RGB", (128, 96), (128, 128, 128))
        detections, _ = detector.detect(img)

        assert len(detections) == 2  # box1 被 NMS 抑制
        by_name = {catalog.names[d.class_id]: d for d in detections}
        # box0: letterbox 空间 (27,27)-(37,37) -> 原图 (54,38)-(74,58)
        d0 = by_name[catalog.names[0]]
        assert d0.confidence == pytest.approx(0.9)
        assert [round(v, 1) for v in d0.bbox] == [54.0, 38.0, 74.0, 58.0]
        assert catalog.names[1] in by_name


class TestRunInference:
    def test_structure(self, mock_detector):
        data = run_inference(mock_detector, make_suitcase_image(320, 240))
        assert data["request_id"].startswith("req-")
        assert data["image_id"].startswith("img-")
        assert data["image_width"] == 320 and data["image_height"] == 240
        assert data["model_version"] == "suitcase-parts-mock-v0"
        assert data["inference_time_ms"] > 0
        assert data["total_time_ms"] >= data["inference_time_ms"]
        assert len(data["detections"]) >= 3
        assert data["visualization_base64"] is None
        # 置信度降序
        confs = [d["confidence"] for d in data["detections"]]
        assert confs == sorted(confs, reverse=True)
        det = data["detections"][0]
        assert set(det) == {"suitcase_id", "class_id", "class_name", "confidence", "bbox"}
        assert det["suitcase_id"] == 0
        assert len(det["bbox"]) == 4

    def test_request_id_passthrough_and_visualize(self, mock_detector):
        import base64

        data = run_inference(
            mock_detector,
            make_suitcase_image(320, 240),
            request_id="req-fixed-001",
            visualize=True,
        )
        assert data["request_id"] == "req-fixed-001"
        raw = base64.b64decode(data["visualization_base64"])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
