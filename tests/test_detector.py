"""检测后端单元测试：mock 确定性、NMS、ONNX 后处理链路、推理流水线、两阶段检测。"""
from __future__ import annotations

import json
import sys
import time
import types

import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.services.detector import (
    BaseDetector,
    MockDetector,
    RawDetection,
    TwoStageDetector,
    UltralyticsDetector,
    create_detector,
    multiclass_nms,
    nms_numpy,
    same_class_nms,
)
from app.services.pipeline import run_inference, warmup_detector
from app.utils.classes import load_class_catalog
from tests.conftest import make_suitcase_image


@pytest.fixture(scope="module")
def catalog():
    """权威类别表（configs/classes.yaml）：模块级加载一次，供各用例做 id↔名称映射与断言。"""
    return load_class_catalog("configs/classes.yaml")


@pytest.fixture(scope="module")
def settings():
    """模块级 Settings：mock 后端的公共配置，避免各用例重复构造。"""
    # associate 显式关闭：断言 suitcase_id 占位语义，隔离本地 .env
    return Settings(backend="mock", associate=False)


@pytest.fixture(scope="module")
def mock_detector(catalog, settings):
    """模块级共享的 MockDetector：无模型文件依赖且输出确定，用例间复用同一实例。"""
    return MockDetector(catalog, settings)


class TestMockDetector:
    """Mock 后端行为面：同图确定性、输出合法性与核心部件覆盖。"""

    def test_deterministic(self, mock_detector):
        """同一张图连续检测两次：(class_id, confidence, bbox) 逐项一致；耗时必须为正。

        mock 以缩略图哈希播种伪随机序列，确定性是接口联调与快照比对的前提。
        """
        img = Image.open(__import__("io").BytesIO(make_suitcase_image()))
        d1, ms1 = mock_detector.detect(img)
        d2, ms2 = mock_detector.detect(img)
        assert [(d.class_id, d.confidence, d.bbox) for d in d1] == [
            (d.class_id, d.confidence, d.bbox) for d in d2
        ]
        assert ms1 > 0

    def test_output_validity(self, mock_detector, catalog):
        """320x240 输入的输出合法性：至少 3 个部件（箱体+拉杆+轮子），且逐项校验
        class_id 在类别表范围内、置信度 (0,1]、bbox 在图内并满足 x1<x2 / y1<y2——
        对应真实场景「任意尺寸输入不得产生越界或倒置框」。
        """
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
        """mock 固定布局必含三个核心部件类别：suitcase_body、suitcase_wheel、
        telescopic_handle——对应「一张行李箱照片至少应认出箱体、拉杆与轮子」的真实场景。
        V1.7 合并后还应有既有 backpack（并入标签分类）与新标签示例 suitcase。
        """
        img = Image.open(__import__("io").BytesIO(make_suitcase_image()))
        detections, _ = mock_detector.detect(img)
        names = {mock_detector.catalog.names[d.class_id] for d in detections}
        assert {"suitcase_body", "suitcase_wheel", "telescopic_handle"} <= names
        assert {"backpack", "suitcase"} <= names
        assert "soft_bag" not in names


class TestNms:
    """nms_numpy / multiclass_nms 纯函数：重叠抑制、离散保留、跨类别隔离与空输入边界。"""

    def test_suppress_overlapping(self):
        """按置信度降序贪心抑制：box1 与最高分 box0 的 IoU=81/119≈0.68（>0.5）被抑制，
        离散的 box2 保留（keep=[0,2]），验证 NMS 的基本抑制行为。
        """
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        keep = nms_numpy(boxes, scores, 0.5)
        assert keep == [0, 2]

    def test_keep_all_disjoint(self):
        """两个互不重叠的框（IoU=0）全部保留，keep 顺序即置信度降序。"""
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        assert nms_numpy(boxes, scores, 0.5) == [0, 1]

    def test_multiclass_keeps_cross_class_overlap(self):
        """与 test_suppress_overlapping 同样的高重叠框，但类别不同（参数 classes=0/1）：
        多类 NMS 按类别隔离执行，跨类别重叠不互相抑制，两者都保留。
        """
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        classes = np.array([0, 1])
        keep = multiclass_nms(boxes, scores, classes, 0.5)
        assert sorted(keep) == [0, 1]

    def test_multiclass_suppress_same_class(self):
        """同样的高重叠框但同类（参数 classes=3/3）：类内 NMS 正常生效，只保留最高分的 box0。"""
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        classes = np.array([3, 3])
        assert multiclass_nms(boxes, scores, classes, 0.5) == [0]

    def test_empty(self):
        """全空输入（0 框）直接返回空列表：NMS 不应触发除零或索引错误。"""
        assert multiclass_nms(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), 0.5) == []


class TestOnnxPostprocess:
    """用手工构造的假 ONNX 模型验证 OnnxDetector 的完整后处理链路。"""

    def _make_fake_onnx(self, tmp_path, nc: int = 3):
        """构造只含 Constant 节点的假 YOLO 锚点头模型，不依赖真实权重。

        输出张量 (1, 4+nc, 3)：通道 0~3 为 cx,cy,w,h（letterbox 64 空间像素），
        通道 4~6 为类别分数；输入声明 [1,3,64,64]，imgsz 由此解析为 64。
        box0=cls0/.9，box1=与 box0 高重叠的 cls0/.85，box2=cls1/.6（独立位置）。
        """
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
        """锚点头（one-to-many）端到端：假模型输出 (1, 4+3, 3)（通道=cx,cy,w,h + 3 类分数），
        经 128x96→64 letterbox、置信度过滤、多类 NMS、坐标还原后应剩 2 个检测。

        验证点：imgsz/head_layout 取自模型事实（锚点头仍走 NMS 链路）；同类高重叠的
        box1 被抑制；box0 的 letterbox 空间角点 (27,27)-(37,37) 按 pad_y=8、scale=0.5
        还原为原图 (54,38)-(74,58)；box2（cls1）按类别名可索引。
        """
        from app.services.detector import OnnxDetector

        weights = self._make_fake_onnx(tmp_path)
        settings = Settings(backend="onnx", conf_threshold=0.5, iou_threshold=0.5)
        detector = OnnxDetector(weights, catalog, settings)
        assert detector.imgsz == 64
        assert detector.head_layout == "anchor"  # one-to-many 头：仍走 NMS 链路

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

    def test_cuda_ep_fallback_reports_cpu(self, tmp_path, catalog):
        """请求 device=cuda 但 ORT 无可用 CUDA EP 时设备名按实际回退 cpu：
        上报设备必须等于实际执行设备，否则 /model/info 与排障日志会误导。"""
        from app.services.detector import OnnxDetector

        weights = self._make_fake_onnx(tmp_path)
        settings = Settings(backend="onnx", device="cuda")
        detector = OnnxDetector(weights, catalog, settings)
        # 无 GPU 环境（CI/本机）应回退 cpu；真有 CUDA EP 的机器保持 cuda——
        # 两种情况下「上报值 = 实际 providers」都必须成立
        has_cuda = "CUDAExecutionProvider" in detector.session.get_providers()
        assert detector.device_name == ("cuda" if has_cuda else "cpu")

    def test_channel_mapping_from_meta(self, tmp_path, catalog):
        """meta.json 记录训练侧类别表时，通道按名称映射而非序号对齐。

        同数量的重排/改名若只按通道序号对齐 classes.yaml，会静默错标全部
        输出且无任何告警——这里是 ONNX 后端与 .pt 后端（按名称映射）的关键差异。
        """
        from app.services.detector import OnnxDetector

        version_dir = tmp_path / "v-perm"
        weights_dir = version_dir / "weights"
        weights_dir.mkdir(parents=True)
        weights = weights_dir / "model.onnx"
        self._make_fake_onnx(tmp_path).replace(weights)
        # 训练侧类别表：channel 0 = telescopic_handle、1 = suitcase_body、2 = fixed_handle
        # （与当前 classes.yaml 的 id 顺序不同，模拟 V1.5 式重排）
        (version_dir / "meta.json").write_text(
            json.dumps(
                {
                    "version": "v-perm",
                    "classes": [
                        {"id": 0, "name": "telescopic_handle"},
                        {"id": 1, "name": "suitcase_body"},
                        {"id": 2, "name": "fixed_handle"},
                    ],
                }
            ),
            encoding="utf-8",
        )

        detector = OnnxDetector(
            weights, catalog, Settings(backend="onnx", conf_threshold=0.5, iou_threshold=0.5)
        )
        img = Image.new("RGB", (128, 96), (128, 128, 128))
        detections, _ = detector.detect(img)

        by_name = {catalog.names[d.class_id]: d for d in detections}
        # box0 是通道 0（conf .9）-> telescopic_handle；序号对齐会错解成 suitcase_body
        assert "telescopic_handle" in by_name
        assert by_name["telescopic_handle"].confidence == pytest.approx(0.9)
        # box2 是通道 1（conf .6）-> suitcase_body
        assert "suitcase_body" in by_name
        assert by_name["suitcase_body"].confidence == pytest.approx(0.6)

    def _make_fake_end2end_onnx(self, tmp_path, max_det: int = 300):
        """构造 YOLO26 one-to-one（端到端）头的假模型：输出 (1, 300, 6)。"""
        import onnx
        from onnx import TensorProto, helper

        preds = np.zeros((1, max_det, 6), dtype=np.float32)
        # row0: cls0 conf .9，letterbox 空间 (27,27)-(37,37)
        preds[0, 0] = [27, 27, 37, 37, 0.9, 0]
        # row1: 与 row0 同类高重叠 conf .85——端到端头已自行去重，服务端不再二次 NMS
        preds[0, 1] = [28, 28, 38, 38, 0.85, 0]
        # row2: 低于置信度阈值
        preds[0, 2] = [5, 5, 15, 15, 0.3, 1]
        # row3: 类别 id 超出类别体系（模型类别多于 classes.yaml）
        preds[0, 3] = [5, 40, 15, 50, 0.7, 99]

        out_vi = helper.make_tensor_value_info(
            "output0", TensorProto.FLOAT, [1, max_det, 6]
        )
        in_vi = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
        node = helper.make_node(
            "Constant",
            [],
            ["output0"],
            value=helper.make_tensor(
                "preds", TensorProto.FLOAT, preds.shape, preds.flatten().tolist()
            ),
        )
        graph = helper.make_graph([node], "fake_yolo26_e2e", [in_vi], [out_vi])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        path = tmp_path / "fake_e2e.onnx"
        onnx.save(model, path)
        return path

    def test_end2end_head_detected_from_shape(self, tmp_path, catalog):
        """(1, 300, 6) 输出必须识别为端到端头，不能把 300 误算成类别数（296）。"""
        from app.services.detector import OnnxDetector

        weights = self._make_fake_end2end_onnx(tmp_path)
        detector = OnnxDetector(weights, catalog, Settings(backend="onnx", conf_threshold=0.5))
        assert detector.head_layout == "end2end"
        assert detector.num_classes == len(catalog.classes)

    def test_stale_meta_does_not_override_shape(self, tmp_path, catalog):
        """meta.json 与输出形状冲突时以形状为准（手改 ONNX 未同步 meta 的场景）。"""
        from app.services.detector import OnnxDetector

        version_dir = tmp_path / "suitcase-parts-v1"
        weights_dir = version_dir / "weights"
        weights_dir.mkdir(parents=True)
        weights = weights_dir / "model.onnx"
        self._make_fake_end2end_onnx(tmp_path).replace(weights)
        # meta 故意写成 one-to-many，但模型实际是 (1, 300, 6) 端到端头
        (version_dir / "meta.json").write_text(
            json.dumps({"version": "suitcase-parts-v1", "onnx": {"head": "one-to-many"}}),
            encoding="utf-8",
        )

        detector = OnnxDetector(weights, catalog, Settings(backend="onnx"))
        assert detector.head_layout == "end2end"  # 形状是事实，meta 只做核对
        assert detector.model_version == "suitcase-parts-v1"

    def test_end2end_decode(self, tmp_path, catalog):
        """端到端解码：阈值过滤、越界类别丢弃、坐标还原、按置信度降序、跳过 NMS。"""
        from app.services.detector import OnnxDetector

        weights = self._make_fake_end2end_onnx(tmp_path)
        settings = Settings(backend="onnx", conf_threshold=0.5, iou_threshold=0.5)
        detector = OnnxDetector(weights, catalog, settings)

        img = Image.new("RGB", (128, 96), (128, 128, 128))
        detections, _ = detector.detect(img)

        # row1 与 row0 同类高重叠仍保留（无 NMS）；row2 低置信、row3 类别越界均被丢弃
        assert len(detections) == 2
        assert detections[0].class_id == 0
        assert detections[0].confidence == pytest.approx(0.9)
        assert [round(v, 1) for v in detections[0].bbox] == [54.0, 38.0, 74.0, 58.0]
        assert detections[1].confidence == pytest.approx(0.85)
        confs = [d.confidence for d in detections]
        assert confs == sorted(confs, reverse=True)


# ---------------------------------------------------------------------------
# Ultralytics 后端替身：不依赖真实 ultralytics/torch，只实现 detect() 用到的访问路径
# ---------------------------------------------------------------------------


class _FakeScalar:
    """标量张量替身：只实现 box.cls.item() / box.conf.item() 访问路径。"""

    def __init__(self, value: float):
        self._value = value

    def item(self) -> float:
        return self._value


class _FakeRow:
    """行张量替身：只实现 box.xyxy[0].tolist() 访问路径。"""

    def __init__(self, values: list[float]):
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _FakeBox:
    """单个检测框替身：cls/conf 为标量替身，xyxy 为单行列表（真 tensor 形状是 (1,4)）。"""

    def __init__(self, cls_id: int, conf: float, xyxy: list[float]):
        self.cls = _FakeScalar(cls_id)
        self.conf = _FakeScalar(conf)
        self.xyxy = [_FakeRow(xyxy)]


class _FakeResults:
    """predict() 返回的 Results 替身：boxes 可迭代，speed 可为 dict / None。"""

    def __init__(self, boxes: list[_FakeBox], speed):
        self.boxes = boxes
        self.speed = speed


def _install_fake_yolo(monkeypatch, *, speed=None, results=None) -> None:
    """把伪 ultralytics 模块注入 sys.modules（detect() 内延迟 from ultralytics import YOLO）。

    speed：Results.speed 的值（dict=库内分段计时；None=无有效速度数据的兼容场景）；
    results：predict() 的返回值，None 时返回带两个标准检测框的单元素列表。
    """

    class _FakeYOLO:
        def __init__(self, weights: str):
            self.names = {0: "suitcase_body", 1: "suitcase_wheel"}

        def predict(self, *, source, imgsz, conf, iou, device, verbose):
            time.sleep(0.02)  # 壁钟回退路径可测：predict 全程至少 ~20ms，与 speed 值拉开量级
            if results is not None:
                return results
            boxes = [
                _FakeBox(0, 0.9, [10.0, 20.0, 300.0, 400.0]),
                _FakeBox(1, 0.5, [30.0, 350.0, 60.0, 390.0]),
            ]
            return [_FakeResults(boxes, speed)]

    fake_module = types.ModuleType("ultralytics")
    fake_module.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)


class TestUltralyticsDetector:
    """Ultralytics 后端：推理耗时口径（库内前向分段计时优先、壁钟兑底）与类别映射。"""

    def _make_detector(self, tmp_path, catalog) -> UltralyticsDetector:
        """构造指向临时 .pt 的 UltralyticsDetector（权重内容无关，替身 YOLO 不读文件）。"""
        weights = tmp_path / "v1" / "weights" / "best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"fake-pt")
        settings = Settings(backend="ultralytics", model_path=str(weights))
        return UltralyticsDetector(weights, catalog, settings)

    def test_inference_time_uses_library_speed(self, monkeypatch, tmp_path, catalog):
        """speed["inference"] 可用时直接采用：耗时等于库内前向分段计时（纯前向口径，不含等锁/预处理）。"""
        _install_fake_yolo(
            monkeypatch, speed={"preprocess": 3.0, "inference": 12.5, "postprocess": 4.0}
        )
        detector = self._make_detector(tmp_path, catalog)
        detections, ms = detector.detect(Image.new("RGB", (64, 64)))
        assert ms == pytest.approx(12.5)
        assert [(d.class_id, d.confidence) for d in detections] == [
            (catalog.by_name("suitcase_body").id, pytest.approx(0.9)),
            (catalog.by_name("suitcase_wheel").id, pytest.approx(0.5)),
        ]
        assert detections[0].bbox == (10.0, 20.0, 300.0, 400.0)

    @pytest.mark.parametrize(
        "speed",
        [{}, {"preprocess": 1.0}, {"inference": 0.0}, None],
        ids=["empty-dict", "missing-key", "zero-value", "none-value"],
    )
    def test_inference_time_falls_back_to_wall_clock(
        self, monkeypatch, tmp_path, catalog, speed
    ):
        """speed 缺失/无 inference 键/非正值/None：回退 predict() 全程壁钟时间（≥ 20ms）。"""
        _install_fake_yolo(monkeypatch, speed=speed)
        detector = self._make_detector(tmp_path, catalog)
        detections, ms = detector.detect(Image.new("RGB", (64, 64)))
        assert ms >= 15.0  # 替身 sleep 20ms（留调度余量）；speed 路径只可能返回 12.5 一类小值
        assert len(detections) == 2

    def test_empty_results_wall_clock(self, monkeypatch, tmp_path, catalog):
        """predict() 返回空列表：无检测、耗时走壁钟兑底（恒为正）。"""
        _install_fake_yolo(monkeypatch, results=[])
        detector = self._make_detector(tmp_path, catalog)
        detections, ms = detector.detect(Image.new("RGB", (64, 64)))
        assert detections == []
        assert ms > 0


class TestRunInference:
    """run_inference 流水线结构契约：响应字段与耗时口径、置信度排序、ID 透传与可视化输出。"""

    def test_structure(self, mock_detector):
        """输出字典结构与口径：req-/img- 前缀 ID、图片宽高回显、mock 版本名、
        total_time_ms ≥ inference_time_ms、检测按置信度降序、未请求可视化时为 null；
        单条检测字段集合固定，associate=False 时 suitcase_id 占位 0（未启用归属关联）。
        """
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
        """显式 request_id 原样透传（不重新生成）；visualize=True 时返回 base64 PNG
        叠加图（以 PNG 魔数校验确实编码了一张图）。
        """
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

    def test_visualize_with_zero_detections(self, catalog):
        """visualize=true 且零检测时也返回叠加图（原图），不能返回 null。"""
        import base64

        settings = Settings(backend="mock", associate=False)
        detector = _FakeDetector(catalog, settings, lambda image: [])  # 注入恒空检出的假内层
        data = run_inference(detector, make_suitcase_image(320, 240), visualize=True)
        assert data["detections"] == []
        raw = base64.b64decode(data["visualization_base64"])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"


class TestMetaClassNames:
    """meta.json 类别表解析：正式列表格式 + 手工字典/字符串列表兼容。"""

    def test_formats(self):
        """_meta_class_names 兼容三种 meta 类别表写法：正式的 [{"id", "name"}] 列表、
        手工写的 {"0": name} 字典（按数字键升序还原顺序）、纯字符串列表；
        输出统一为名称列表——meta 格式小偏差不应让加载方崩溃。
        """
        from app.services.detector import _meta_class_names

        assert _meta_class_names([{"id": 0, "name": "a"}, {"id": 1, "name": "b"}]) == [
            "a",
            "b",
        ]
        assert _meta_class_names({"1": "b", "0": "a"}) == ["a", "b"]
        assert _meta_class_names(["a", "b"]) == ["a", "b"]


class TestDiscoverModelFile:
    """权重发现顺序：auto/onnx 优先 ONNX，ultralytics 只认 .pt。"""

    def _make_weights(self, root, version: str, files: dict[str, bytes], age: float = 0.0):
        """在 root/<版本>/weights/ 下写出指定权重文件；age>0 时把 mtime 前移，
        模拟更旧的版本目录（发现逻辑跨版本按 mtime 取最新）。
        """
        import os
        import time

        w = root / version / "weights"
        w.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            p = w / name
            p.write_bytes(content)
            if age:
                old = time.time() - age
                os.utime(p, (old, old))
        return w

    def test_default_prefers_onnx(self, tmp_path):
        """同版本目录同时存在 best.pt 与 model.onnx：默认（auto/onnx 后端）优先 ONNX。"""
        from app.services.detector import discover_model_file

        self._make_weights(tmp_path, "v1", {"best.pt": b"p", "model.onnx": b"o"})
        assert discover_model_file(tmp_path).name == "model.onnx"

    def test_prefer_pt_returns_best_pt(self, tmp_path):
        """prefer_onnx=False（ultralytics 后端）时返回 best.pt，而非同目录的 model.onnx。"""
        from app.services.detector import discover_model_file

        w = self._make_weights(tmp_path, "v1", {"best.pt": b"p", "model.onnx": b"o"})
        assert discover_model_file(tmp_path, prefer_onnx=False) == w / "best.pt"

    def test_prefer_pt_skips_onnx_only_versions(self, tmp_path):
        """更新的 ONNX 不能劫持 ultralytics 后端的 .pt 发现。"""
        from app.services.detector import discover_model_file

        self._make_weights(tmp_path, "v1", {"model.onnx": b"o"})  # 只有更新的 ONNX
        w2 = self._make_weights(tmp_path, "v2", {"best.pt": b"p"}, age=5000)
        assert discover_model_file(tmp_path, prefer_onnx=False) == w2 / "best.pt"

    def test_no_candidates_returns_none(self, tmp_path):
        """目录内没有任何 <版本>/weights/ 候选时返回 None，由调用方决定回退或报错。"""
        from app.services.detector import discover_model_file

        assert discover_model_file(tmp_path, prefer_onnx=False) is None


class TestCreateDetectorErrors:
    """后端与权重后缀不匹配时给出可操作的错误，而不是裸异常/晦涩报错。"""

    def test_onnx_backend_with_pt_file(self, tmp_path, catalog):
        """backend=onnx 却指定 .pt 权重：抛 ValueError 且错误信息含 export_model 提示——
        后端/权重后缀不匹配必须给出可操作的修复建议，而非加载阶段的晦涩报错。
        """
        pt = tmp_path / "best.pt"
        pt.write_bytes(b"stub")
        settings = Settings(backend="onnx", model_path=str(pt))
        with pytest.raises(ValueError) as ei:
            create_detector(settings, catalog)
        assert "export_model" in str(ei.value)

    def test_ultralytics_backend_with_onnx_file(self, tmp_path, catalog):
        """backend=ultralytics 却指定 .onnx 权重：抛 ValueError 且提示改用 backend=onnx——
        反方向的不匹配同样要求错误信息可操作。
        """
        onnx = tmp_path / "model.onnx"
        onnx.write_bytes(b"stub")
        settings = Settings(backend="ultralytics", model_path=str(onnx))
        with pytest.raises(ValueError) as ei:
            create_detector(settings, catalog)
        assert "backend=onnx" in str(ei.value)


class _FakeDetector(BaseDetector):
    """按图片尺寸返回预置检测结果的假内层检测器（两阶段测试用）。"""

    backend = "fake"

    def __init__(self, catalog, settings, func):
        super().__init__(catalog, settings)
        self._func = func  # image -> list[(class_name, conf, bbox)]

    def detect(self, image: Image.Image):
        """按预置函数生成 RawDetection：class_name 经类别表转 id；耗时取 max(实测, 0.1) 毫秒。"""
        import time as _time

        t0 = _time.perf_counter()
        out = []
        for name, conf, bbox in self._func(image):
            out.append(
                RawDetection(
                    class_id=self.catalog.by_name(name).id, confidence=conf, bbox=bbox
                )
            )
        ms = (_time.perf_counter() - t0) * 1000.0
        return out, max(ms, 0.1)


class TestSameClassNms:
    """same_class_nms：只对同类高重叠框去重、异类重叠保留——两阶段跨裁剪合并的基础。"""

    def test_suppress_same_class_only(self):
        """三个框中两个同类高重叠、一个异类同样重叠：仅同类对被抑制、异类保留
        （类内去重语义，防止跨裁剪合并时误删不同部件）。
        """
        dets = [
            RawDetection(3, 0.9, (0, 0, 100, 20)),
            RawDetection(3, 0.8, (2, 0, 102, 20)),   # 同类高重叠 -> 抑制
            RawDetection(1, 0.7, (2, 0, 102, 20)),   # 异类高重叠 -> 保留
        ]
        kept = same_class_nms(dets, 0.5)
        assert sorted(d.class_id for d in kept) == [1, 3]

    def test_keep_disjoint(self):
        """同类但空间不重叠的两个框都保留（IoU=0 不触发抑制）。"""
        dets = [
            RawDetection(3, 0.9, (0, 0, 10, 10)),
            RawDetection(3, 0.8, (50, 50, 60, 60)),
        ]
        assert len(same_class_nms(dets, 0.5)) == 2


class TestTwoStageDetector:
    """两阶段裁剪检测（设计文档 V1.3 4.4：职责解耦 + 坐标逆映射 + 跨裁剪去重）。"""

    def _two_stage(self, catalog, func, **kw):
        """构造「假内层检测器 + TwoStageDetector 包装」组合。

        func(image) 按图片尺寸返回 (class_name, conf, bbox) 列表——用图片尺寸区分
        一阶段全图与二阶段裁剪图，从而分别控制两个阶段的检出行为。
        """
        settings = Settings(backend="mock", iou_threshold=0.5, **kw)
        inner = _FakeDetector(catalog, settings, func)
        return TwoStageDetector(inner, catalog, settings), inner

    def test_stage_decoupling(self, catalog):
        """一阶段只输出大目标（stage 1），小目标被过滤；耗时为两阶段之和。"""

        def func(image):
            if image.size == (640, 480):  # 一阶段全图
                return [
                    ("suitcase_body", 0.95, (100, 100, 500, 400)),
                    ("fixed_handle", 0.9, (280, 80, 360, 110)),
                    ("suitcase_wheel", 0.9, (120, 380, 160, 420)),      # stage 2：一阶段应过滤
                    ("luggage_tag", 0.85, (450, 150, 480, 190)),  # stage 2：一阶段应过滤
                ]
            return []  # 二阶段裁剪图上无检出

        detector, _ = self._two_stage(catalog, func)
        dets, ms = detector.detect(Image.new("RGB", (640, 480)))
        names = [catalog.names[d.class_id] for d in dets]
        assert names == ["suitcase_body", "fixed_handle"]  # 仅 stage 1，按置信度降序
        assert ms > 0

    def test_crop_mapping_back_to_original(self, catalog):
        """二阶段小目标按裁剪偏移逆映射回原图坐标（含外扩与边界裁剪）。"""
        # 主体框 (100,100,500,400)：bw=400, bh=300，外扩 0.15
        #   cx1 = 100-60=40, cy1 = 100-45=55, cx2 = 500+60=560, cy2 = 400+45=445
        # 裁剪框 (40,55,560,445)，size (520,390) != (640,480)
        wheel_orig = (120, 380, 160, 420)

        def func(image):
            if image.size == (640, 480):
                return [("suitcase_body", 0.95, (100, 100, 500, 400))]
            # 裁剪图上的小目标（相对坐标），逆映射后应回到 wheel_orig
            return [("suitcase_wheel", 0.9, (120 - 40, 380 - 55, 160 - 40, 420 - 55))]

        detector, _ = self._two_stage(catalog, func)
        dets, _ = detector.detect(Image.new("RGB", (640, 480)))
        by_name = {catalog.names[d.class_id]: d for d in dets}
        assert by_name["suitcase_wheel"].bbox == pytest.approx(wheel_orig)

    def test_cross_crop_dedup(self, catalog):
        """重叠裁剪区域重复检出同一小目标 -> 同类 NMS 去重后仅保留一个。"""
        # body1 (100,100,400,400) -> crop1 (55,55,445,445) size (390,390)
        # body2 (300,100,600,400) -> crop2 (255,55,640,445) size (385,390)（cx2 受图宽裁剪）
        # 重叠区域内同一轮子目标原图坐标 (315,300,355,340)
        target = (315, 300, 355, 340)

        def func(image):
            if image.size == (640, 480):
                return [
                    ("suitcase_body", 0.95, (100, 100, 400, 400)),
                    ("suitcase_body", 0.9, (300, 100, 600, 400)),
                ]
            if image.size == (390, 390):  # crop1，偏移 (55,55)
                return [("suitcase_wheel", 0.9, (target[0] - 55, target[1] - 55,
                                        target[2] - 55, target[3] - 55))]
            if image.size == (385, 390):  # crop2，偏移 (255,55)
                return [("suitcase_wheel", 0.9, (target[0] - 255, target[1] - 55,
                                        target[2] - 255, target[3] - 55))]
            return []

        detector, _ = self._two_stage(catalog, func)
        dets, _ = detector.detect(Image.new("RGB", (640, 480)))
        wheels = [d for d in dets if catalog.names[d.class_id] == "suitcase_wheel"]
        assert len(wheels) == 1  # 两个裁剪图各自检出后，逆映射为同一原图位置，同类 NMS 去重
        assert wheels[0].bbox == pytest.approx(target)

    def test_no_body_no_stage2(self, catalog):
        """一阶段没有 suitcase_body 时不进入二阶段（不做任何裁剪推理）；
        wheel 属 stage 2 被一阶段过滤，最终输出为空列表。
        """
        def func(image):
            return [("suitcase_wheel", 0.9, (10, 10, 30, 30))] if image.size == (640, 480) else []

        detector, _ = self._two_stage(catalog, func)
        dets, _ = detector.detect(Image.new("RGB", (640, 480)))
        assert dets == []  # 无主体框 -> 不进入二阶段；wheel 又被一阶段过滤

    def test_create_detector_wraps_mock(self, catalog, monkeypatch):
        """经环境变量 SUITCASE_BACKEND/SUITCASE_TWO_STAGE 驱动 create_detector 的真实装配路径：
        mock 内层被包装为 TwoStageDetector，backend 标识变为 two-stage(mock)，版本名透传内层。
        """
        monkeypatch.setenv("SUITCASE_BACKEND", "mock")
        monkeypatch.setenv("SUITCASE_TWO_STAGE", "true")
        settings = Settings()
        detector = create_detector(settings, catalog)
        assert isinstance(detector, TwoStageDetector)
        assert detector.backend == "two-stage(mock)"
        assert detector.model_version == "suitcase-parts-mock-v0"

    def test_two_stage_mock_end_to_end(self, catalog, monkeypatch):
        """mock 内层 + 两阶段包装的完整推理流水线：坐标均在原图范围内。"""
        monkeypatch.setenv("SUITCASE_BACKEND", "mock")
        monkeypatch.setenv("SUITCASE_TWO_STAGE", "true")
        settings = Settings()
        detector = create_detector(settings, catalog)
        data = run_inference(detector, make_suitcase_image(640, 480))
        assert data["detections"]
        # 分层集合从类别配置推导，类别表增删时不必逐条改测试
        stage1 = {c.name for c in catalog.classes if c.stage == 1}
        stage2 = {c.name for c in catalog.classes if c.stage == 2}
        assert stage1 and stage2 and not (stage1 & stage2)
        for det in data["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480
            if det["class_name"] not in stage1:  # 二阶段输出必须落在某个裁剪区内
                assert det["class_name"] in stage2


class TestWarmupDetector:
    """启动期预热的契约：整链路可跑通、逐次返回耗时；包装器/后端无感知。"""

    def test_mock_warmup_returns_durations(self, mock_detector):
        """mock 后端预热：返回 runs 条非负耗时（detect 内部口径），不抛异常。"""
        durations = warmup_detector(mock_detector, runs=3)
        assert len(durations) == 3
        assert all(d >= 0.0 for d in durations)

    def test_warmup_through_two_stage_wrapper(self, catalog):
        """预热走的是 detect() 整链路，两阶段包装器也应被整体跑通。"""
        settings = Settings(backend="mock", two_stage=True)
        detector = create_detector(settings, catalog)
        assert detector.backend == "two-stage(mock)"
        assert len(warmup_detector(detector, runs=1)) == 1
