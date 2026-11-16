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


def load_class_catalog(path: str | Path) -> ClassCatalog:
    """加载并校验 classes.yaml，返回 ClassCatalog（配置错误 fail-fast 拒绝启动）。

    校验项：stage 只能是 1/2（两阶段分层）；id 必须从 0 起连续编号（输出
    通道/下标对齐的前提）；name 不得重复（按名映射依赖唯一性）。
    """
    file = resolve_path(path)
    if not file.exists():
        raise FileNotFoundError(f"类别配置不存在: {file}")
    raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    classes: list[ClassMeta] = []
    for item in raw.get("classes") or []:
        stage = int(item.get("stage", 1))
        if stage not in (1, 2):
            raise ValueError(f"类别 stage 必须是 1 或 2（V1.3 4.4 两阶段分层）: {item.get('name')}")
        classes.append(
            ClassMeta(
                id=int(item["id"]),
                name=str(item["name"]),
                cn_name=str(item.get("cn_name", item["name"])),
                group=str(item.get("group", "")),
                color=tuple(int(v) for v in item.get("color", (255, 255, 255))),
                first_batch=bool(item.get("first_batch", False)),
                note=str(item.get("note", "")),
                stage=stage,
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
    return ClassCatalog(version=str(raw.get("version", "unknown")), classes=classes)
