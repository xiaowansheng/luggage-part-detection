"""整箱/包裹级标签分类（V1.7 并入检测类别表）：配置内容、校验规则与查询/推理接口。"""
from __future__ import annotations

import yaml

import pytest

from app.utils.classes import load_class_catalog
from app.utils.label_categories import load_label_catalog

# 用户给定的 9 类标签分类权威表：(label_id, 英文标签, 中文名称, 视觉核心依据, 典型正样本)
EXPECTED_LABELS = [
    (0, "suitcase", "拉杆箱/行李箱", "规则箱体轮廓 + 轮座/伸缩拉杆（合并硬壳与软壳）",
     ["PC箱", "铝镁箱", "牛津布登机箱"]),
    (1, "backpack", "背包/双肩包", "偏水滴/椭圆轮廓、双肩带或挂扣、顶部常有提环",
     ["通勤双肩包", "登山包", "书包"]),
    (2, "duffel_tote", "手提包/旅行袋", "横向长条或扁平袋形、无刚性箱框、手提带/单肩带",
     ["帆布旅行袋", "健身包", "托特包"]),
    (3, "cardboard_box", "纸箱", "瓦楞纸/牛皮纸纹理、直边折角、常有封箱胶带或面单",
     ["快递箱", "搬家纸箱", "彩盒"]),
    (4, "wrapped_luggage", "塑封/缠膜行李", "表面覆盖拉伸膜/保护膜、高反光且原边缘被包裹弱化",
     ["打包机缠膜后的箱子或袋子"]),
    (5, "sack_plastic", "编织袋/塑料袋", "完全无骨架、强褶皱、轮廓随重力摊开或鼓胀",
     ["蛇皮袋", "大号购物袋", "捆扎衣物包"]),
    (6, "tube_cylinder", "筒状/管状件", "长径比明显偏大、截面近似圆形、易滚动",
     ["海报筒", "钓竿筒", "画筒", "卷毯"]),
    (7, "oversized_special", "异形/超规大件", "明显偏离常规包箱几何、结构组合复杂",
     ["高尔夫球包", "滑雪板包", "乐器箱", "婴儿车", "宠物箱"]),
    (8, "other_unknown", "其他/未知", "严重遮挡、残缺、无法归入上述 8 类",
     ["仅露出一角、糊成团的兜底样本"]),
]

# label_id 0~8 对应的检测类别 id：
# 既有 backpack 直接复用为 label_id 1（class_id 6），其余 8 类按表尾追加为 7~14。
EXPECTED_LABEL_CLASS_IDS = [7, 6, 8, 9, 10, 11, 12, 13, 14]

# 15 类按 id 顺序：原 7 类（id 6 backpack 与标签合并）+ 表尾新增 8 类
EXPECTED_CLASS_NAMES = [
    "suitcase_body", "telescopic_handle", "fixed_handle", "suitcase_wheel", "luggage_tag",
    "luggage_tray", "backpack",
    "suitcase", "duffel_tote", "cardboard_box", "wrapped_luggage",
    "sack_plastic", "tube_cylinder", "oversized_special", "other_unknown",
]


class TestRepoLabelConfig:
    """仓库 configs/classes.yaml 中并入的 9 类标签分类内容与查询方法。"""

    def test_config_matches_authoritative_table(self):
        """9 条标签的 label_id、对应 class_id、英文名、中文名、视觉依据、典型正样本逐项一致。"""
        catalog = load_label_catalog("configs/classes.yaml")
        assert catalog.version == "suitcase-parts-classes-v5"
        assert catalog.names == [row[1] for row in EXPECTED_LABELS]
        assert [c.class_id for c in catalog.labels] == EXPECTED_LABEL_CLASS_IDS
        actual = [
            (c.label_id, c.name, c.cn_name, c.visual_basis, list(c.typical_samples))
            for c in catalog.labels
        ]
        assert actual == EXPECTED_LABELS

    def test_lookup_by_id_and_name(self):
        """by_id / by_name 命中返回元数据，不存在返回 None；列表访问方法按顺序返回英文名。"""
        catalog = load_label_catalog("configs/classes.yaml")
        assert catalog.by_id(0).name == "suitcase"
        assert catalog.by_id(0).class_id == 7
        assert catalog.by_id(1).name == "backpack"
        assert catalog.by_id(1).class_id == 6
        assert catalog.by_id(8).name == "other_unknown"
        assert catalog.by_name("duffel_tote").label_id == 2
        assert catalog.by_id(9) is None
        assert catalog.by_name("not_a_label") is None
        assert catalog.names == [c.name for c in catalog.labels]

    def test_merged_into_detection_classes(self):
        """V1.7 将 9 类并入检测类别表：总 15 类，既有 backpack（id 6）直接合并为 label_id 1，不重名不重复。"""
        part_catalog = load_class_catalog("configs/classes.yaml")
        label_catalog = load_label_catalog("configs/classes.yaml")
        assert len(part_catalog.classes) == 15
        assert part_catalog.names == EXPECTED_CLASS_NAMES
        assert len(set(part_catalog.names)) == len(part_catalog.names)
        assert part_catalog.by_name("suitcase_body").id == 0
        assert part_catalog.by_name("backpack").id == 6
        assert part_catalog.by_name("backpack").label_id == 1
        assert part_catalog.by_name("suitcase").id == 7
        # 标签条目按 label_id 排序后的 class_id 映射（backpack 复用 id 6）
        assert {c.label_id: c.id for c in part_catalog.label_classes} == dict(
            enumerate(EXPECTED_LABEL_CLASS_IDS)
        )
        assert [c.label_id for c in part_catalog.label_classes] == list(range(9))
        # 标签视图只包含 9 类整箱/包裹标签，不含部件检测类别
        assert label_catalog.by_name("backpack").class_id == 6
        assert label_catalog.by_name("suitcase_body") is None
        assert "suitcase_body" not in label_catalog.names


def _valid_entry(
    class_id: int = 0,
    label_id: int = 0,
    name: str = "suitcase",
) -> dict:
    """构造一个合法的标签分类类别条目（classes.yaml 格式），供校验用例改坏单个字段。"""
    return {
        "id": class_id,
        "label_id": label_id,
        "name": name,
        "cn_name": "拉杆箱/行李箱",
        "group": "标签分类",
        "color": [0, 150, 136],
        "stage": 1,
        "first_batch": True,
        "visual_basis": "规则箱体轮廓 + 轮座/伸缩拉杆",
        "typical_samples": ["PC箱", "铝镁箱"],
    }


def _write_config(tmp_path, classes, version="test-v1"):
    """写入临时 classes yaml 并返回路径。"""
    path = tmp_path / "classes.yaml"
    payload = {"version": version, "classes": classes}
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


class TestLabelCatalogValidation:
    """统一类别表中标签字段的 fail-fast 校验：缺文件、跳号/重号、重名与空字段都必须拒绝。"""

    def test_missing_file(self, tmp_path):
        """配置文件不存在时抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError, match="类别配置不存在"):
            load_class_catalog(tmp_path / "missing.yaml")

    @pytest.mark.parametrize("raw", ["", "- a\n- b\n", "classes: []\n"])
    def test_missing_or_empty_classes(self, tmp_path, raw):
        """顶层不是映射或 classes 为空时拒绝加载；无标签条目派生视图也拒绝。"""
        path = tmp_path / "classes.yaml"
        path.write_text(raw, encoding="utf-8")
        if raw.startswith("classes: []"):
            assert load_class_catalog(path).classes == []
            with pytest.raises(ValueError, match="没有标签分类条目"):
                load_label_catalog(path)
            return
        with pytest.raises(ValueError, match="顶层必须是映射"):
            load_class_catalog(path)

    def test_non_contiguous_label_ids(self, tmp_path):
        """label_id 必须从 0 起连续：跳号会导致按 id 对齐的标签错位。"""
        path = _write_config(
            tmp_path,
            [_valid_entry(0, 0, "suitcase"), _valid_entry(1, 2, "backpack")],
        )
        with pytest.raises(ValueError, match="label_id 必须从 0 开始连续编号"):
            load_class_catalog(path)

    def test_duplicate_label_ids(self, tmp_path):
        """重复 label_id 同样违反连续编号约束（排序后与 0..n-1 不等）。"""
        path = _write_config(
            tmp_path,
            [_valid_entry(0, 0, "suitcase"), _valid_entry(1, 0, "backpack")],
        )
        with pytest.raises(ValueError, match="label_id 必须从 0 开始连续编号"):
            load_class_catalog(path)

    def test_duplicate_names(self, tmp_path):
        """英文名 name 必须全局唯一（按名查找依赖唯一键）。"""
        path = _write_config(
            tmp_path,
            [_valid_entry(0, 0, "suitcase"), _valid_entry(1, 1, "suitcase")],
        )
        with pytest.raises(ValueError, match="name 重复"):
            load_class_catalog(path)

    @pytest.mark.parametrize("field", ["name", "cn_name", "visual_basis"])
    def test_empty_required_text(self, tmp_path, field):
        """name / cn_name / visual_basis 为空或全空白时拒绝加载。"""
        entry = _valid_entry()
        entry[field] = "   "
        path = _write_config(tmp_path, [entry])
        if field == "name":
            with pytest.raises(ValueError, match="name 不能为空"):
                load_class_catalog(path)
        else:
            with pytest.raises(ValueError, match=f"标签分类 {field} 不能为空"):
                load_class_catalog(path)

    @pytest.mark.parametrize("samples", [None, [], "PC箱", ["PC箱", ""], [123]])
    def test_invalid_typical_samples(self, tmp_path, samples):
        """typical_samples 必须是非空字符串列表，防止写错后静默产出空提示。"""
        entry = _valid_entry()
        if samples is None:
            entry.pop("typical_samples")
        else:
            entry["typical_samples"] = samples
        path = _write_config(tmp_path, [entry])
        with pytest.raises(ValueError, match="typical_samples"):
            load_class_catalog(path)

    def test_partial_label_fields_rejected(self, tmp_path):
        """出现 visual_basis 却缺少 label_id 时拒绝加载，避免半套标签配置静默漏标。"""
        entry = _valid_entry()
        entry.pop("label_id")
        path = _write_config(tmp_path, [entry])
        with pytest.raises(ValueError, match="缺少 label_id"):
            load_class_catalog(path)

    def test_entry_must_be_mapping(self, tmp_path):
        """classes 的元素必须是映射，不能是裸字符串。"""
        path = _write_config(tmp_path, ["suitcase"])
        with pytest.raises(ValueError, match="必须是映射"):
            load_class_catalog(path)


class TestLabelCategoriesApi:
    """GET /api/v1/label-categories 与 /model/info、/detect 的合并类别口径。"""

    def test_list_endpoint(self, client):
        """接口返回版本、数量 9 与按 label_id 升序排列的完整标签字段（含对应 class_id）。"""
        r = client.get("/api/v1/label-categories")
        assert r.status_code == 200
        body = r.json()
        assert body["code"] == 0 and body["message"] == "success"
        data = body["data"]
        assert data["version"] == "suitcase-parts-classes-v5"
        assert data["count"] == 9
        labels = data["labels"]
        assert [x["label_id"] for x in labels] == list(range(9))
        assert [x["class_id"] for x in labels] == EXPECTED_LABEL_CLASS_IDS
        actual = [
            (x["label_id"], x["name"], x["cn_name"], x["visual_basis"], x["typical_samples"])
            for x in labels
        ]
        assert actual == EXPECTED_LABELS

    def test_model_info_contains_merged_classes(self, client):
        """/model/info 为 15 类：原 7 类（backpack 并入标签）+ 表尾新增 8 类。"""
        info = client.get("/api/v1/model/info").json()["data"]
        assert info["class_count"] == 15
        assert [c["name"] for c in info["classes"]] == EXPECTED_CLASS_NAMES
        assert len(info["classes"]) == 15

    def test_detect_emits_label_classes(self, client, sample_jpeg):
        """合并后的标签进入推理流程：backpack 仍是 class_id 6（label_id 1），suitcase 为 class_id 7（label_id 0）。"""
        r = client.post(
            "/api/v1/detect",
            files=[("file", ("a.jpg", sample_jpeg, "image/jpeg"))],
        )
        assert r.status_code == 200
        detections = r.json()["data"]["detections"]
        by_name = {d["class_name"]: d for d in detections}
        assert by_name["backpack"]["class_id"] == 6
        assert by_name["suitcase"]["class_id"] == 7
        assert "soft_bag" not in by_name
