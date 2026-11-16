"""模型版本目录与 meta.json 读写（app 服务端与 scripts 训练脚本共用）。

目录约定：models/<版本>/weights/<权重文件>，meta.json 位于 models/<版本>/ 下。
"""
from __future__ import annotations

import json
from pathlib import Path


def version_dir(weights: Path) -> Path:
    """weights/best.pt -> 所在的模型版本目录 models/<版本>/。"""
    return weights.parent.parent


def meta_path(weights: Path) -> Path:
    """权重对应的 meta.json 路径：models/<版本>/meta.json（与 weights 同版本目录）。"""
    return version_dir(weights) / "meta.json"


def load_meta(weights: Path) -> dict:
    """读取 meta.json；文件缺失或 JSON 损坏一律返回空 dict（缺元数据只降级、不阻断推理）。"""
    path = meta_path(weights)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # JSON 损坏/编码异常同样降级，由调用方按字段缺省处理
        return {}


def save_meta(weights: Path, meta: dict) -> dict:
    """合并写入 meta.json，返回合并后的完整内容。"""
    path = meta_path(weights)
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(meta)  # 浅合并：新键覆盖同名旧键，历史字段保留
    # ensure_ascii=False 保留中文可读；indent=2 便于手工查看/编辑
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return existing


def resolve_version(weights: Path, explicit: str = "") -> str:
    """版本名优先级：显式指定 > meta.json > 版本目录名。"""
    if explicit:
        return explicit
    return load_meta(weights).get("version") or version_dir(weights).name
