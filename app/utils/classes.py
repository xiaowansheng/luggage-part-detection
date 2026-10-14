"""类别体系加载：configs/classes.yaml 的权威解析入口。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.config import resolve_path


@dataclass(frozen=True)
class ClassMeta:
    id: int
    name: str
    cn_name: str
    group: str
    color: tuple[int, int, int]
    first_batch: bool
    note: str = ""
    # 两阶段检测职责分层（设计文档 V1.3 4.4）：1 = 大目标（一阶段全图），2 = 小目标（二阶段裁剪放大）
    stage: int = 1


@dataclass(frozen=True)
class ClassCatalog:
    version: str
    classes: list[ClassMeta]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    def by_id(self, class_id: int) -> ClassMeta | None:
        for c in self.classes:
            if c.id == class_id:
                return c
        return None

    def by_name(self, name: str) -> ClassMeta | None:
        for c in self.classes:
            if c.name == name:
                return c
        return None


def load_class_catalog(path: str | Path) -> ClassCatalog:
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
    ids = [c.id for c in classes]
    if sorted(ids) != list(range(len(classes))):
        raise ValueError(f"类别 id 必须从 0 开始连续编号，当前: {ids}")
    names = [c.name for c in classes]
    if len(set(names)) != len(names):
        raise ValueError(f"类别 name 重复: {names}")
    return ClassCatalog(version=str(raw.get("version", "unknown")), classes=classes)
