"""整箱/包裹标签分类接口（V1.7 起由统一类别表 configs/classes.yaml 派生）。

9 类整箱/包裹标签已并入检测类别表（label_id 0~8；backpack 复用原 class_id 6，
其余 8 类为 class_id 7~14），由同一检测模型输出检测框；本接口返回该子集的
label_id、class_id、名称、视觉依据与典型正样本，完整 15 类见 /api/v1/model/info。
"""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.api.response import ok
from app.schemas.labels import LabelCategoryListData

router = APIRouter(prefix="/api/v1")


@router.get("/label-categories", summary="整箱/包裹标签分类表（9 类，class_id 6 及 7~14）")
def label_categories(request: Request):
    """返回标签分类视图版本、数量与完整列表；输出过 LabelCategoryListData 校验后返回。"""
    catalog = request.app.state.label_catalog
    data = {
        "version": catalog.version,
        "count": len(catalog.labels),
        "labels": [
            {
                "class_id": c.class_id,
                "label_id": c.label_id,
                "name": c.name,
                "cn_name": c.cn_name,
                "visual_basis": c.visual_basis,
                "typical_samples": list(c.typical_samples),
            }
            for c in catalog.labels
        ],
    }
    LabelCategoryListData.model_validate(data)
    return ok(data)
