"""统一业务错误。

设计文档 7.1：错误响应复用相同外层结构，`code` 非 0 时 `message` 给出
可直接展示的原因，HTTP 状态码与 `code` 语义一致（413/415/422/429 等）。
因此这里直接令 code 等于 HTTP 状态码。
"""


class ApiError(Exception):
    """业务异常基类（设计文档 7.1）：由 main.py 的统一异常处理器转成 {code, message, data} 响应。"""
    def __init__(self, status_code: int, message: str, code: int | None = None):
        """status_code：HTTP 状态码；message：可直接展示给调用方的原因；code：业务错误码，None 时取 status_code。"""
        super().__init__(message)
        self.status_code = status_code
        self.code = code if code is not None else status_code
        self.message = message


def file_too_large(message: str) -> ApiError:
    """内容超过大小上限（413 Payload Too Large）：单图上传、批量请求体、图片长边/像素数超限等。"""
    return ApiError(413, message)


def unsupported_format(message: str) -> ApiError:
    """文件格式不支持（415 Unsupported Media Type）：后缀白名单外，或内容嗅探不是 JPEG/PNG。"""
    return ApiError(415, message)


def decode_failed(message: str) -> ApiError:
    """图片解码失败（422 Unprocessable Entity）：内容为空、损坏或不是可解码图片，重试无意义。"""
    return ApiError(422, message)


def too_many_requests(message: str) -> ApiError:
    """并发/频率超限（429 Too Many Requests）：批量任务并发上限、调试脚本任务并发上限等。"""
    return ApiError(429, message)


def bad_request(message: str) -> ApiError:
    """请求本身有误（400 Bad Request）：空文件、缺少必需参数、列表为空等调用方需修正的问题。"""
    return ApiError(400, message)


def invalid_request(message: str) -> ApiError:
    """请求体/参数校验失败（422，语义与 FastAPI 自动校验一致）。"""
    return ApiError(422, message)


def not_found(message: str) -> ApiError:
    """目标资源不存在或已过期（404 Not Found）：job_id、调试任务、数据集文件等。"""
    return ApiError(404, message)


def forbidden(message: str) -> ApiError:
    """已认证但无权访问（403，调试台本机限制等场景）。"""
    return ApiError(403, message)
