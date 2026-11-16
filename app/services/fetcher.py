"""批量图片引用拉取（设计文档 V1.3 7.1/7.2）。

批量接口不接收文件流直传（100 张 × 20 MB 会形成最大约 2 GB 的请求体，
打崩网关与内存），仅接收图片的对象存储 URL / 内网共享路径列表，
由 Worker 异步拉取解码（本模块即 Worker 的拉取实现）。

支持的引用形式：
- ``http://`` / ``https://`` ：流式下载，超过单图大小上限（413）即中止；
  SSRF 防护：下载前对目标主机解析出的全部 IP 做地址策略检查，
  重定向的每一跳同样检查（链路本地/云元数据/组播/保留地址一律拒绝；
  环回与私网地址默认放行——内网对象存储是文档化用法，
  生产可用 ``SUITCASE_BATCH_URL_ALLOW_PRIVATE_IP=false`` 收紧）；
- 本地路径或 ``file://`` URL ：必须位于 ``SUITCASE_BATCH_LOCAL_DIR``
  白名单目录内（防任意文件读取），空配置时禁止一切本地路径引用。

所有失败均抛 :class:`app.errors.ApiError`（code 即逐图错误码，
对应设计文档 V1.3 7.4 的“每张图的独立错误码”）。
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlparse

from app import errors
from app.config import Settings, resolve_path

logger = logging.getLogger(__name__)

# Windows 盘符形如 file:///C:/x.jpg -> strip 后为 /C:/x.jpg，去掉多余前导斜杠
_DRIVE_PREFIX = re.compile(r"^/([A-Za-z]:[\\/])")

_DOWNLOAD_CHUNK = 64 * 1024  # 流式下载分块大小（字节）：按块累计大小，超限即中止


def _ip_blocked(ip_text: str, allow_private: bool) -> bool:
    """地址策略：链路本地（含云元数据 169.254.169.254）/组播/保留/未指定地址
    无论开关一律拒绝；环回与私网地址由 allow_private 决定（生产收紧时拒绝）。"""
    try:
        ip = ipaddress.ip_address(ip_text)
    except ValueError:
        return True  # 解析不出来的一律拒绝
    # IPv4-mapped IPv6（如 ::ffff:127.0.0.1）按内嵌 IPv4 判定，防绕过
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip.is_loopback:
        # 环回由开关决定（本机 minio 等用法）；IPv6 的 ::/8 保留池含环回，
        # 必须先于 is_reserved 判定，否则 ::1 会被误归入「一律拒绝」
        return not allow_private
    if ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        return True
    if allow_private:
        return False
    return not ip.is_global


def _assert_ref_host_allowed(url: str, settings: Settings) -> None:
    """校验 http(s) 引用目标：DNS 解析后对全部地址做策略检查，任一命中即拒。

    重定向的每一跳也走这里，因此同时限制协议只能 http(s)：否则 302 跳到
    file:// / ftp:// 等协议会绕过地址策略或读取本机文件。

    注：校验与 urlopen 各自解析一次 DNS，理论上存在 rebinding 窗口；
    内网 POC 场景可接受，收紧模式下建议再加出口防火墙作为纵深防线。
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise errors.bad_request(
            f"图片引用仅支持 http/https（重定向目标不允许 {parsed.scheme or '无协议'}）: {url}"
        )
    host = parsed.hostname or ""
    if not host:
        raise errors.bad_request(f"图片引用缺少主机名: {url}")
    try:
        addrinfos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise errors.bad_request(f"图片引用主机无法解析: {host} ({exc})") from exc
    allow_private = settings.batch_url_allow_private_ip
    # getaddrinfo 返回该主机的全部地址（IPv4/IPv6）：逐个过策略，任一命中即整单拒绝
    blocked = sorted(
        {
            info[4][0]
            for info in addrinfos
            if _ip_blocked(info[4][0], allow_private)
        }
    )
    if blocked:
        hint = (
            "链路本地/云元数据/组播/保留地址无论开关一律拒绝"
            if allow_private
            else "内网对象存储请保持 SUITCASE_BATCH_URL_ALLOW_PRIVATE_IP=true（默认）"
        )
        raise errors.bad_request(
            f"不允许的图片引用目标地址（环回/保留/私网被拒）: {host} -> {blocked}；{hint}"
        )


class _RedirectGuard(urllib.request.HTTPRedirectHandler):
    """重定向每一跳都过同一套地址策略，防止 302 跳到内网/元数据目标。"""

    def __init__(self, settings: Settings):
        """暂存 settings，让每一跳重定向复用与首跳相同的地址策略。"""
        super().__init__()
        self._settings = settings

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """重定向钩子：目标先过协议+地址策略校验，不合规抛 400，跳转即中止。

        抛出的 ApiError 在 _fetch_http 中原样 re-raise，错误码语义与首跳一致。
        """
        _assert_ref_host_allowed(newurl, self._settings)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_image(ref: str, settings: Settings) -> tuple[str, bytes]:
    """把图片引用（URL / 内网路径）拉取为 (filename, image_bytes)；失败抛 ApiError。"""
    ref = (ref or "").strip()
    if not ref:
        raise errors.bad_request("图片引用为空")
    if urlparse(ref).scheme.lower() in ("http", "https"):
        return _fetch_http(ref, settings)
    return _fetch_local(ref, settings)


def _fetch_http(ref: str, settings: Settings) -> tuple[str, bytes]:
    """流式下载 http(s) 引用；下载失败/超时 -> 400，超大小上限 -> 413。

    下载前校验目标地址策略（SSRF 防护），重定向的每一跳同样校验。
    """
    chunks: list[bytes] = []
    try:
        _assert_ref_host_allowed(ref, settings)
        req = urllib.request.Request(
            ref, headers={"User-Agent": "suitcase-parts-worker/1.0"}
        )
        opener = urllib.request.build_opener(_RedirectGuard(settings))
        with opener.open(req, timeout=settings.batch_fetch_timeout_seconds) as resp:
            # 边读边累计大小：超限立即中止下载，不把超大响应整体读入内存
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
    # 文件名取 URL 路径末段（先 URL 解码）；无路径可取时兜底固定名
    filename = Path(unquote(urlparse(ref).path)).name or "download.jpg"
    return filename, data


def _fetch_local(ref: str, settings: Settings) -> tuple[str, bytes]:
    """读取白名单目录内的本地文件；不在白名单/不存在 -> 400，超限 -> 413。"""
    if not settings.batch_local_dir:
        raise errors.bad_request(
            "未配置本地路径白名单（SUITCASE_BATCH_LOCAL_DIR），禁止本地路径引用"
        )
    # 白名单根目录：resolve 消除 .. 与符号链接，后续 relative_to 判定的是真实路径
    root = resolve_path(settings.batch_local_dir).resolve()

    # file:// URL 先剥前缀，再规整路径开头的斜杠（Windows 盘符处理见 _DRIVE_PREFIX）
    raw = ref
    if raw.startswith("file://"):
        raw = raw[len("file://"):]
        raw = _DRIVE_PREFIX.sub(r"\1", raw)

    path = Path(raw)
    if not path.is_absolute():
        path = root / path  # 相对路径一律限制在白名单内解析
    path = path.resolve()

    # resolve 后再校验包含关系：../ 与符号链接等逃逸手段都会在这一步暴露
    try:
        path.relative_to(root)
    except ValueError:
        raise errors.bad_request(f"本地路径不在允许目录内: {ref}") from None
    if not path.is_file():
        raise errors.bad_request(f"图片文件不存在: {ref}")

    # 有界读取代替「先 stat 后 read」：检查与读取之间文件被替换/增长时，
    # stat 的大小限制会被绕过；一次最多读 max+1 字节，读超即拒（TOCTOU 收口）
    try:
        with path.open("rb") as fh:
            data = fh.read(settings.max_upload_bytes + 1)
    except OSError as exc:
        raise errors.bad_request(f"图片文件读取失败: {ref} ({exc})") from exc
    if not data:
        raise errors.bad_request(f"图片文件为空: {ref}")
    if len(data) > settings.max_upload_bytes:
        raise errors.file_too_large(
            f"图片 {path.name} 大小超过上限 {settings.max_upload_mb:.1f} MB"
        )
    return path.name, data
