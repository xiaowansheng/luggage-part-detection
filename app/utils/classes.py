"""类别体系加载：configs/classes.yaml 的权威解析入口。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.config import resolve_path


@dataclass(frozen=True)
class ClassMeta:
    """单个类别的权威元数据（classes.yaml 一条记录的只读内存形态）。"""

    id: int  # 权威 id，从 0 起连续编号（模型输出通道/数组下标按它对齐）
    name: str  # 英文标识：YOLO 训练名、API 输出与按名映射的键
    cn_name: str  # 中文显示名：可视化标签/前端展示
    group: str  # 部件分组描述（自由文本，不参与检测逻辑）
    color: tuple[int, int, int]  # 可视化 RGB 配色
    first_batch: bool  # 是否一期首批类别（与后续储备批次区分的口径标记，不参与逻辑）
    note: str = ""  # 备注自由文本
    # 两阶段检测职责分层（设计文档 V1.3 4.4）：1 = 大目标（一阶段全图），2 = 小目标（二阶段裁剪放大）
    stage: int = 1
    # 整箱/包裹级标签分类字段（V1.7 起与部件检测同表）：仅标签分类目标填写。
    # label_id 从 0 起连续编号；未填（None）表示普通部件/载体检测类别。
    label_id: int | None = None
    visual_basis: str = ""  # 标签分类视觉核心依据
    typical_samples: tuple[str, ...] = ()  # 标签分类典型正样本


@dataclass(frozen=True)
class ClassCatalog:
    """权威类别表：全服务共享的类别 id/名称/元数据唯一来源。"""

    version: str  # classes.yaml 顶层 version；缺失时记为 "unknown"
    classes: list[ClassMeta]  # 按 yaml 顺序排列，与 id 顺序一致（id 连续校验保证）

    @property
    def names(self) -> list[str]:
        """全部类别英文名，顺序与 classes 一致。"""
        return [c.name for c in self.classes]

    def by_id(self, class_id: int) -> ClassMeta | None:
        """按权威 id 查元数据；不存在返回 None。"""
        for c in self.classes:
            if c.id == class_id:
                return c
        return None

    def by_name(self, name: str) -> ClassMeta | None:
        """按英文名查元数据；不存在返回 None（调用方自行决定回退策略）。"""
        for c in self.classes:
            if c.name == name:
                return c
        return None

    @property
    def label_classes(self) -> list[ClassMeta]:
        """全部整箱/包裹级标签分类条目，按 label_id 升序排列。"""
        return sorted(
            (c for c in self.classes if c.label_id is not None),
            key=lambda c: c.label_id,
        )


def _load_typical_samples(item: dict, name: str) -> tuple[str, ...]:
    """解析标签分类典型正样本：必须为非空字符串列表，避免写错后静默产出空提示。"""
    raw = item.get("typical_samples")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"标签分类 typical_samples 必须是非空列表: {name}")
    samples: list[str] = []
    for sample in raw:
        if not isinstance(sample, str) or not sample.strip():
            raise ValueError(f"标签分类 typical_samples 只能包含非空字符串: {name}")
        samples.append(sample.strip())
    return tuple(samples)


def load_class_catalog(path: str | Path) -> ClassCatalog:
    """加载并校验 classes.yaml，返回 ClassCatalog（配置错误 fail-fast 拒绝启动）。

    校验项：stage 只能是 1/2（两阶段分层）；id 必须从 0 起连续编号（输出
    通道/下标对齐的前提）；name 不得重复（按名映射依赖唯一性）；带
    label_id 的标签分类条目需满足 label_id 从 0 起连续且 name / cn_name /
    visual_basis 非空、typical_samples 为非空字符串列表。
    """
    file = resolve_path(path)
    if not file.exists():
        raise FileNotFoundError(f"类别配置不存在: {file}")
    raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"类别配置顶层必须是映射: {file}")
    classes: list[ClassMeta] = []
    for item in raw.get("classes") or []:
        if not isinstance(item, dict):
            raise ValueError(f"类别条目必须是映射: {item!r}")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError("类别 name 不能为空")
        stage = int(item.get("stage", 1))
        if stage not in (1, 2):
            raise ValueError(f"类别 stage 必须是 1 或 2（V1.3 4.4 两阶段分层）: {name}")
        # 标签分类字段：只要出现任一标签字段，就必须完整合法（避免半套配置静默漏标）
        has_label_fields = any(
            k in item for k in ("label_id", "visual_basis", "typical_samples")
        )
        label_id_raw = item.get("label_id")
        label_id: int | None = None
        visual_basis = ""
        typical_samples: tuple[str, ...] = ()
        if has_label_fields or label_id_raw is not None:
            if label_id_raw is None:
                raise ValueError(f"标签分类缺少 label_id: {name}")
            label_id = int(label_id_raw)
            cn_name_label = str(item.get("cn_name", "")).strip()
            if not cn_name_label:
                raise ValueError(f"标签分类 cn_name 不能为空: {name}")
            visual_basis = str(item.get("visual_basis", "")).strip()
            if not visual_basis:
                raise ValueError(f"标签分类 visual_basis 不能为空: {name}")
            typical_samples = _load_typical_samples(item, name)
        classes.append(
            ClassMeta(
                id=int(item["id"]),
                name=name,
                cn_name=str(item.get("cn_name", name)),
                group=str(item.get("group", "")),
                color=tuple(int(v) for v in item.get("color", (255, 255, 255))),
                first_batch=bool(item.get("first_batch", False)),
                note=str(item.get("note", "")),
                stage=stage,
                label_id=label_id,
                visual_basis=visual_basis,
                typical_samples=typical_samples,
            )
        )
    # id 连续性：detector 侧用 id 做数组下标/输出通道对齐，跳号会导致错位
    ids = [c.id for c in classes]
    if sorted(ids) != list(range(len(classes))):
        raise ValueError(f"类别 id 必须从 0 开始连续编号，当前: {ids}")
    # 名称唯一性：按名映射（如 suitcase_body）依赖唯一键
    names = [c.name for c in classes]
    if len(set(names)) != len(names):
        raise ValueError(f"类别 name 重复: {names}")
    # 标签分类 label_id 连续性：按 label_id 对齐标注/接口输出，跳号或重号都会错位
    label_ids = [c.label_id for c in classes if c.label_id is not None]
    if label_ids and sorted(label_ids) != list(range(len(label_ids))):
        raise ValueError(f"标签分类 label_id 必须从 0 开始连续编号，当前: {label_ids}")
    return ClassCatalog(version=str(raw.get("version", "unknown")), classes=classes)
