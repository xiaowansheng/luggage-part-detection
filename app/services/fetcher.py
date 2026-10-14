"""批量图片引用拉取（设计文档 V1.3 7.1/7.2）。

批量接口不接收文件流直传（100 张 × 20 MB 会形成最大约 2 GB 的请求体，
打崩网关与内存），仅接收图片的对象存储 URL / 内网共享路径列表，
由 Worker 异步拉取解码（本模块即 Worker 的拉取实现）。

支持的引用形式：
- ``http://`` / ``https://`` ：流式下载，超过单图大小上限（413）即中止；
- 本地路径或 ``file://`` URL ：必须位于 ``SUITCASE_BATCH_LOCAL_DIR``
  白名单目录内（防任意文件读取），空配置时禁止一切本地路径引用。

所有失败均抛 :class:`app.errors.ApiError`（code 即逐图错误码，
对应设计文档 V1.3 7.4 的“每张图的独立错误码”）。
"""
from __future__ import annotations

import logging
import re
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlparse

from app import errors
from app.config import Settings, resolve_path

logger = logging.getLogger(__name__)

# Windows 盘符形如 file:///C:/x.jpg -> strip 后为 /C:/x.jpg，去掉多余前导斜杠
_DRIVE_PREFIX = re.compile(r"^/([A-Za-z]:[\\/])")

_DOWNLOAD_CHUNK = 64 * 1024


def fetch_image(ref: str, settings: Settings) -> tuple[str, bytes]:
    """把图片引用（URL / 内网路径）拉取为 (filename, image_bytes)；失败抛 ApiError。"""
    ref = (ref or "").strip()
    if not ref:
        raise errors.bad_request("图片引用为空")
    if ref.startswith(("http://", "https://")):
        return _fetch_http(ref, settings)
    return _fetch_local(ref, settings)


def _fetch_http(ref: str, settings: Settings) -> tuple[str, bytes]:
    """流式下载 http(s) 引用；下载失败/超时 -> 400，超大小上限 -> 413。"""
    chunks: list[bytes] = []
    try:
        req = urllib.request.Request(
            ref, headers={"User-Agent": "suitcase-parts-worker/1.0"}
        )
        with urllib.request.urlopen(
            req, timeout=settings.batch_fetch_timeout_seconds
        ) as resp:
            size = 0
            while True:
                chunk = resp.read(_DOWNLOAD_CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise errors.file_too_large(
                        f"图片下载超过大小上限 {settings.max_upload_mb:.1f} MB: {ref}"
                    )
                chunks.append(chunk)
    except errors.ApiError:
        raise
    except Exception as exc:
        raise errors.bad_request(f"图片下载失败: {ref} ({exc})") from exc

    data = b"".join(chunks)
    if not data:
        raise errors.bad_request(f"图片下载内容为空: {ref}")
    filename = Path(unquote(urlparse(ref).path)).name or "download.jpg"
    return filename, data


def _fetch_local(ref: str, settings: Settings) -> tuple[str, bytes]:
    """读取白名单目录内的本地文件；不在白名单/不存在 -> 400，超限 -> 413。"""
    if not settings.batch_local_dir:
        raise errors.bad_request(
            "未配置本地路径白名单（SUITCASE_BATCH_LOCAL_DIR），禁止本地路径引用"
        )
    root = resolve_path(settings.batch_local_dir).resolve()

    raw = ref
    if raw.startswith("file://"):
        raw = raw[len("file://"):]
        raw = _DRIVE_PREFIX.sub(r"\1", raw)

    path = Path(raw)
    if not path.is_absolute():
        path = root / path  # 相对路径一律限制在白名单内解析
    path = path.resolve()

    try:
        path.relative_to(root)
    except ValueError:
        raise errors.bad_request(f"本地路径不在允许目录内: {ref}") from None
    if not path.is_file():
        raise errors.bad_request(f"图片文件不存在: {ref}")

    size = path.stat().st_size
    if size == 0:
        raise errors.bad_request(f"图片文件为空: {ref}")
    if size > settings.max_upload_bytes:
        raise errors.file_too_large(
            f"图片 {path.name} 大小 {size / 1024 / 1024:.2f} MB "
            f"超过上限 {settings.max_upload_mb:.1f} MB"
        )
    return path.name, path.read_bytes()
