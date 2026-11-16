"""调试台推理：在主检测器之外，按调试参数构造并缓存独立的检测器实例。

为什么不直接改 ``app.state.detector`` 的 settings：那是正在对外服务的实例，
调试时改置信度/分辨率会串到线上请求上。这里用 Settings 副本构造独立检测器，
按「参数签名」缓存——同参数复用已加载的权重（模型加载成本高，ONNX/PyTorch
都在百毫秒到秒级），最多保留 ``DEBUG_DETECTOR_CACHE_SIZE`` 份，超出按 LRU 淘汰。

调试推理有两处刻意与业务链路不同：

- 不写难例库（``hard_example_capture=False``）：调阈值扫参时会批量产生「边缘
  置信度」样本，写进难例库等于污染回流数据；
- 不复用全局推理信号量：调试是单人在本地按需触发，与线上并发防护分开计数。
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from app import errors
from app.config import ROOT, Settings, resolve_path
from app.services.detector import (
    BaseDetector,
    create_detector,
    discover_model_file,
    run_inference,
)
from app.utils.classes import ClassCatalog

# 调试检测器缓存上限（份）：调参常见组合就几种，3 份够用且显存/内存可控
DEBUG_DETECTOR_CACHE_SIZE = 3


@dataclass(frozen=True)
class DetectorOverrides:
    """调试推理的参数覆盖；None = 沿用服务配置。"""

    conf: float | None = None  # 置信度阈值覆盖
    iou: float | None = None  # NMS IoU 阈值覆盖
    imgsz: int | None = None  # 推理分辨率覆盖
    two_stage: bool | None = None  # 两阶段裁剪开关覆盖
    associate: bool | None = None  # 部件-箱体几何关联开关覆盖

    def signature(self) -> tuple:
        """缓存键：五个覆盖参数原样组成元组（None 也参与签名，语义是「沿用服务配置」）。"""
        return (self.conf, self.iou, self.imgsz, self.two_stage, self.associate)

    def to_settings(self, base: Settings) -> Settings:
        """把非 None 的覆盖项合并进服务配置副本，并强制关闭难例捕获（理由见模块 docstring）。"""
        update: dict = {"hard_example_capture": False}
        if self.conf is not None:
            update["conf_threshold"] = self.conf
        if self.iou is not None:
            update["iou_threshold"] = self.iou
        if self.imgsz is not None:
            update["inference_image_size"] = self.imgsz
        if self.two_stage is not None:
            update["two_stage"] = self.two_stage
        if self.associate is not None:
            update["associate"] = self.associate
        # model_copy 不重新跑环境变量解析，正是这里需要的：只改调用方给的字段
        return base.model_copy(update=update)


def resolve_weights(settings: Settings) -> Path | None:
    """与 create_detector 相同的权重解析顺序，仅用于页面上展示「实际加载了哪个文件」。"""
    if settings.model_path:
        path = resolve_path(settings.model_path)
        return path if path.exists() else None
    # 与 create_detector 一致：ultralytics 后端只认 .pt，发现顺序不混入 ONNX
    return discover_model_file("models", prefer_onnx=settings.backend != "ultralytics")


class DebugDetectorCache:
    """调试台专用检测器缓存：按参数签名持有至多 max_entries 份独立检测器。

    与主服务检测器（app.state.detector）完全隔离——构造用 Settings 副本，淘汰
    只影响调试页；线程安全由 ``self._lock`` 保证（uvicorn 线程池可能并发进入）。
    """

    def __init__(
        self,
        base_settings: Settings,
        catalog: ClassCatalog,
        max_entries: int = DEBUG_DETECTOR_CACHE_SIZE,
    ):
        """初始化配置基线、类别目录与缓存结构。

        Args:
            base_settings: 服务配置基线，覆盖项在其副本上合并，永不原地修改。
            catalog: 类别目录，原样传给底层检测器。
            max_entries: 缓存上限（份），默认 DEBUG_DETECTOR_CACHE_SIZE，小于 1 按 1 处理。
        """
        self._base = base_settings  # 覆盖项的合并基线，永不原地修改
        self._catalog = catalog
        self._max_entries = max(1, max_entries)  # 容量下限 1：防止 0/负数让缓存永不命中
        # 参数签名 -> (检测器, 元信息)；OrderedDict 按访问序排列，支撑 LRU 淘汰
        self._cache: OrderedDict[tuple, tuple[BaseDetector, dict]] = OrderedDict()
        self._lock = threading.Lock()  # 保护缓存读写与淘汰；权重加载也在锁内（见 get）

    # -- 检测器构造与缓存 ---------------------------------------------------

    def get(self, overrides: DetectorOverrides) -> tuple[BaseDetector, dict]:
        """返回（检测器, 元信息）；同参数命中缓存。"""
        key = overrides.signature()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                detector, meta = hit
                return detector, {**meta, "cache_hit": True}

            # 持有锁加载：避免并发同参数请求各自加载一份权重
            settings = overrides.to_settings(self._base)
            weights = resolve_weights(settings)
            started = time.perf_counter()
            try:
                detector = create_detector(settings, self._catalog)
            except Exception as exc:
                # 包装成 422 invalid_request：权重缺失/加载失败按「参数不可用」交给页面提示，
                # 不当成服务端 500
                raise errors.invalid_request(
                    f"加载检测器失败（backend={settings.backend}, 权重={weights or '未找到'}）: {exc}"
                ) from exc
            load_ms = round((time.perf_counter() - started) * 1000.0, 1)

            meta = {
                "backend": detector.backend,
                "model_version": detector.model_version,
                "model_file": _relative(weights),
                "device": detector.device_name,
                "imgsz": detector.imgsz,
                "conf_threshold": settings.conf_threshold,
                "iou_threshold": settings.iou_threshold,
                "two_stage": settings.two_stage,
                "crop_pad_ratio": settings.crop_pad_ratio,
                "associate": settings.associate,
                "load_time_ms": load_ms,  # 本次加载耗时（毫秒，一位小数），仅首次构造时有意义
                "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "cache_hit": False,
            }
            self._cache[key] = (detector, meta)
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)  # LRU 淘汰，引用释放后由 GC 回收显存
            return detector, dict(meta)

    def invalidate(self) -> int:
        """清空缓存：训练/导出产出新权重后，下次推理重新发现模型文件。"""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    @property
    def size(self) -> int:
        """当前缓存的检测器份数（页面展示 cache.size / capacity 用）。"""
        with self._lock:
            return len(self._cache)

    # -- 推理 ---------------------------------------------------------------

    def infer(
        self,
        image_bytes: bytes,
        overrides: DetectorOverrides,
        *,
        request_id: str | None = None,
        visualize: bool = False,
    ) -> dict:
        """按覆盖参数取检测器跑一次推理，返回结果、检测器元信息与缓存状态。

        Args:
            image_bytes: 原始图片字节，交由 run_inference 做解码与规格校验。
            overrides: 调试参数覆盖，决定命中哪份缓存检测器。
            request_id: 透传给推理链路的请求标识。
            visualize: 是否生成可视化图。

        Returns:
            dict：``result`` 推理结果、``detector`` 命中的检测器元信息、
            ``detections_by_class`` 按类名计数、``cache`` 当前缓存占用。
        """
        detector, meta = self.get(overrides)
        result = run_inference(
            detector, image_bytes, request_id=request_id, visualize=visualize
        )
        counts: dict[str, int] = {}  # 按类名累计检出框数，供前端直接展示汇总
        for det in result["detections"]:
            counts[det["class_name"]] = counts.get(det["class_name"], 0) + 1
        return {
            "result": result,
            "detector": meta,
            "detections_by_class": counts,
            "cache": {"size": self.size, "capacity": self._max_entries},
        }


def _relative(path: Path | None) -> str | None:
    """仓库内路径显示为相对路径，便于直接复制到命令行。"""
    if path is None:
        return None
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
