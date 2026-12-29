"""整箱/包裹级标签分类视图：从统一的 configs/classes.yaml 派生。

V1.7 起标签分类已合并进检测类别表：9 类整箱/包裹标签通过 label_id 0~8 标记，
其中 id 6 backpack 与既有类别合并复用，其余 8 类在表尾为 id 7~14，同时携带
视觉依据字段，由同一检测模型输出检测框。本模块只提供按 label_id 组织的只读
查询视图（供 /api/v1/label-categories 与文档展示使用），不改变检测类别映射；
权威配置与校验入口仍是 app/utils/classes.py::load_class_catalog。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.utils.classes import ClassCatalog, load_class_catalog


@dataclass(frozen=True)
class LabelCategory:
    """单个整箱/包裹标签分类的只读元数据（classes.yaml 中带 label_id 的条目）。"""

    class_id: int  # 对应检测类别 id（V1.7：backpack=6，其余 8 类为 7~14），即检测框输出的 class_id
    label_id: int  # 标签分类 id，从 0 起连续编号（0~8）
    name: str  # 英文标签：分类标注与接口输出的唯一键
    cn_name: str  # 中文名称
    visual_basis: str  # 视觉核心依据（人工/规则判定提示）
    typical_samples: tuple[str, ...] = ()  # 典型正样本列表


@dataclass(frozen=True)
class LabelCategoryCatalog:
    """标签分类只读视图：全服务共享的 label_id/名称/说明唯一来源。"""

    version: str  # 来源 classes.yaml 的顶层 version
    labels: list[LabelCategory]  # 按 label_id 升序排列，与 label_id 顺序一致

    @property
    def names(self) -> list[str]:
        """全部标签英文名，顺序与 labels 一致。"""
        return [c.name for c in self.labels]

    def by_id(self, label_id: int) -> LabelCategory | None:
        """按标签 id 查元数据；不存在返回 None。"""
        for c in self.labels:
            if c.label_id == label_id:
                return c
        return None

    def by_name(self, name: str) -> LabelCategory | None:
        """按英文标签查元数据；不存在返回 None。"""
        for c in self.labels:
            if c.name == name:
                return c
        return None


def label_catalog_from_classes(catalog: ClassCatalog) -> LabelCategoryCatalog:
    """从已加载的 ClassCatalog 派生标签分类视图（配置校验已在加载类别表时完成）。"""
    label_classes = catalog.label_classes
    if not label_classes:
        raise ValueError("类别配置中没有标签分类条目（缺少 label_id 字段）")
    labels = [
        LabelCategory(
            class_id=c.id,
            label_id=c.label_id,
            name=c.name,
            cn_name=c.cn_name,
            visual_basis=c.visual_basis,
            typical_samples=c.typical_samples,
        )
        for c in label_classes
        if c.label_id is not None
    ]
    labels.sort(key=lambda c: c.label_id)
    return LabelCategoryCatalog(version=catalog.version, labels=labels)


def load_label_catalog(path: str | Path) -> LabelCategoryCatalog:
    """加载 classes.yaml 并派生标签分类视图（供脚本/测试直接按路径读取）。"""
    return label_catalog_from_classes(load_class_catalog(path))
