"""标签分类接口数据模型（V1.7 起由 configs/classes.yaml 派生，整箱/包裹级 9 类）。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class LabelCategoryInfo(BaseModel):
    """单个标签分类条目（对应 classes.yaml 中带 label_id 的类别条目）。"""
    class_id: int = Field(description="检测类别 ID（V1.7：backpack=6，其余 8 类为 7~14），检测结果 class_id 与之一致")
    label_id: int = Field(description="标签分类 ID（0~8，从 0 起连续编号），对应 classes.yaml 的 label_id")
    name: str = Field(description="英文标签（唯一键）")
    cn_name: str = Field(description="中文名称")
    visual_basis: str = Field(description="视觉核心依据")
    typical_samples: list[str] = Field(description="典型正样本")


class LabelCategoryListData(BaseModel):
    """GET /label-categories 响应：标签分类视图版本、数量与完整列表。"""
    version: str  # 来源 classes.yaml 的版本号
    count: int  # 标签分类总数
    labels: list[LabelCategoryInfo]  # 标签分类列表（按 label_id 升序，与 classes.yaml 一致）
