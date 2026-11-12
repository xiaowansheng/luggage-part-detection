"""统一业务错误。

设计文档 7.1：错误响应复用相同外层结构，`code` 非 0 时 `message` 给出
可直接展示的原因，HTTP 状态码与 `code` 语义一致（413/415/422/429 等）。
因此这里直接令 code 等于 HTTP 状态码。
"""


class ApiError(Exception):
    def __init__(self, status_code: int, message: str, code: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code if code is not None else status_code
        self.message = message


def file_too_large(message: str) -> ApiError:
    return ApiError(413, message)


def unsupported_format(message: str) -> ApiError:
    return ApiError(415, message)


def decode_failed(message: str) -> ApiError:
    return ApiError(422, message)


def too_many_requests(message: str) -> ApiError:
    return ApiError(429, message)


def bad_request(message: str) -> ApiError:
    return ApiError(400, message)


def invalid_request(message: str) -> ApiError:
    """请求体/参数校验失败（422，语义与 FastAPI 自动校验一致）。"""
    return ApiError(422, message)


def not_found(message: str) -> ApiError:
    return ApiError(404, message)


def forbidden(message: str) -> ApiError:
    """已认证但无权访问（403，调试台本机限制等场景）。"""
    return ApiError(403, message)
