"""统一成功响应外壳（设计文档 7.1：响应统一为 {code, message, data}）。

成功侧由本模块的 ok() 构造（业务 code=0）；错误侧见 app/errors.py 的
ApiError 与 main.py 的统一异常处理器（code 与 HTTP 状态码语义一致）。
放在 api 层是因为响应外壳是接口契约，不属于推理服务层的关注点。
"""
from __future__ import annotations


def ok(data) -> dict:
    """统一成功响应外壳：业务 code=0，data 原样透传。"""
    return {"code": 0, "message": "success", "data": data}
