"""调试台环境探测：依赖版本、GPU、数据集、模型版本、难例库与训练配置快照。

仅供本地调试页使用，不参与业务接口。两点实现约定：

- **GPU 探测进程内只做一次**：判断 CUDA 要 ``import torch``（数秒），页面每次
  刷新环境都付这个代价没有意义；硬件在进程生命周期内不会变。
- **数据集与模型清单每次实时扫描**：训练/导出刚产出的权重必须立刻出现在页面上，
  被缓存挡住会让「刚训完却看不到模型」变成一个假故障。
"""
from __future__ import annotations

import importlib.metadata
import json
import logging
import platform
import sys
import threading
from pathlib import Path

import yaml

from app.config import ROOT, Settings, resolve_path
from app.utils.classes import ClassCatalog

logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # 参与统计/展示的图片扩展名（匹配时统一转小写）
SPLITS = ("train", "val", "test")  # YOLO 数据集的标准划分目录名

# GPU 探测结果进程内缓存（首次 import torch 有启动开销）
_GPU_LOCK = threading.Lock()
_GPU_CACHE: dict | None = None


def _pkg_version(name: str) -> str | None:
    """查询单个包的安装版本号；未安装或元数据异常时返回 None（页面展示为缺失）。"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None  # 环境里没装这个包，属正常情况
    except Exception:  # 元数据损坏时不值得让整个环境页失败
        return None


def probe_gpu() -> dict:
    """探测 torch / CUDA 可用性；结果在进程内缓存。"""
    global _GPU_CACHE
    with _GPU_LOCK:
        if _GPU_CACHE is not None:
            return _GPU_CACHE
        # 版本号先走包元数据查询：即使 import torch 失败，页面也能显示装的是什么版本
        info: dict = {"torch": _pkg_version("torch")}
        try:
            import torch

            cuda = bool(torch.cuda.is_available())
            info.update(
                {
                    "cuda_available": cuda,
                    # torch 编译所针对的 CUDA 运行时版本（与驱动版本是两回事）
                    "cuda_version": getattr(torch.version, "cuda", None),
                    # 可见 GPU 数量；无 CUDA 时恒为 0
                    "device_count": torch.cuda.device_count() if cuda else 0,
                    # 各 GPU 名称列表（按索引顺序）；无 CUDA 时为空列表
                    "devices": (
                        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                        if cuda
                        else []
                    ),
                }
            )
        except Exception as exc:  # 未装 torch（只装了推理依赖）属正常情况
            info.update({"cuda_available": False, "error": f"torch 不可用: {exc}"})
        _GPU_CACHE = info
        return info


def train_config() -> dict:
    """读取 configs/train.yaml；缺失或损坏时返回空 dict（环境页降级展示）。"""
    path = resolve_path("configs/train.yaml")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        # 顶层不是映射（空文件/列表等）时同样按空配置降级
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("读取训练配置失败 %s: %s", path, exc)
        return {}


def dataset_dirs(settings: Settings) -> tuple[Path, Path]:
    """返回（图片根目录, 标注根目录）。

    优先用 SUITCASE_DEBUG_DATASET_DIR 显式指定，否则沿用训练配置里的
    dataset.root / images_dir / labels_dir，保证调试页看到的就是训练脚本用的数据。
    """
    # 显式指定了调试数据集目录时不读训练配置（cfg 置空，images/labels 直接挂在 root 下）
    cfg = (train_config().get("dataset") or {}) if not settings.debug_dataset_dir else {}
    root = (
        resolve_path(settings.debug_dataset_dir)
        if settings.debug_dataset_dir
        else resolve_path(cfg.get("root", "datasets"))
    )
    # 与训练脚本的数据目录约定一致：<root>/images、<root>/labels
    return root / cfg.get("images_dir", "images"), root / cfg.get("labels_dir", "labels")


def _iter_images(directory: Path) -> list[Path]:
    """列出目录下的图片文件（按文件名排序，计数/分页结果稳定）；目录不存在返回空列表。"""
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def scan_dataset(settings: Settings) -> dict:
    """数据集概况：扁平目录 + train/val/test 划分计数 + 标注缺失情况。"""
    images_dir, labels_dir = dataset_dirs(settings)
    flat = _iter_images(images_dir)

    labeled = 0  # 有对应标注文件（含空标注=背景图）的图片数
    empty = 0  # 标注文件存在但为 0 字节：YOLO 语义下的背景图
    missing: list[str] = []  # 完全没有标注文件的图片名，只留前 20 个样例展示
    total_label_bytes = 0  # 标注文件总字节数，用于粗估标注规模
    for img in flat:
        label = labels_dir / f"{img.stem}.txt"
        if not label.exists():
            missing.append(img.name)
            continue
        labeled += 1
        size = label.stat().st_size
        total_label_bytes += size
        if size == 0:
            empty += 1  # 空 txt = 背景图（无目标）

    # split 目录是可选项：目录不存在（连空的都没有）就不进返回值，页面不显示该划分
    splits: dict[str, dict] = {}
    for split in SPLITS:
        split_images = _iter_images(images_dir / split)
        if not split_images and not (images_dir / split).is_dir():
            continue
        split_labels = 0
        for img in split_images:
            if (labels_dir / split / f"{img.stem}.txt").exists():
                split_labels += 1
        splits[split] = {"images": len(split_images), "labels": split_labels}

    return {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "flat_images": len(flat),
        "labeled": labeled,
        "unlabeled": len(missing),
        "empty_labels": empty,
        "label_bytes": total_label_bytes,
        "splits": splits,
        "unlabeled_samples": missing[:20],  # 最多列 20 个，缺失太多时避免响应过大
        # 数据集「可用」判据：扁平目录有图片且至少一张已标注
        "ready": bool(flat) and labeled > 0,
    }


def list_images(
    settings: Settings,
    *,
    split: str = "",
    query: str = "",
    limit: int = 60,
    offset: int = 0,
) -> dict:
    """分页列出数据集图片。

    ``split`` 为空时列扁平原始目录（datasets/images 根下）；该目录为空但已划分时
    退化为汇总各 split（路径带 ``train/`` 前缀），避免划分后调试页突然「没有图片」。
    """
    images_dir, labels_dir = dataset_dirs(settings)
    entries: list[tuple[str, Path]] = []  # (相对 images 根的路径, 实体路径)

    if split:
        entries = [(f"{split}/{p.name}", p) for p in _iter_images(images_dir / split)]
    else:
        flat = _iter_images(images_dir)
        if flat:
            entries = [(p.name, p) for p in flat]
        else:
            for s in SPLITS:
                entries += [(f"{s}/{p.name}", p) for p in _iter_images(images_dir / s)]

    if query:
        # 文件名子串过滤，大小写不敏感
        needle = query.lower()
        entries = [(rel, p) for rel, p in entries if needle in rel.lower()]

    total = len(entries)
    page = entries[offset : offset + limit]
    items = []
    for rel, path in page:
        # 标注路径与图片保持同样的 split 结构
        label = labels_dir / Path(rel).with_suffix(".txt")
        has_label = label.exists()
        items.append(
            {
                "path": rel,
                "name": path.name,
                "split": Path(rel).parent.name if "/" in rel else "",
                "size_kb": round(path.stat().st_size / 1024.0, 1),  # 文件大小（KB，一位小数）
                "has_label": has_label,
                # 非空标注行数：YOLO 标注一行一个框，可当作目标框数参考
                "label_lines": _count_lines(label) if has_label else 0,
            }
        )
    return {"total": total, "offset": offset, "limit": limit, "items": items}


def _count_lines(path: Path) -> int:
    """统计文件的非空行数；读取失败按 0 处理（展示用途，不值得报错）。"""
    try:
        with path.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except Exception:
        return 0


def list_models() -> list[dict]:
    """扫描 models/<版本>/：权重文件、meta.json 关键字段与评估报告清单。"""
    root = resolve_path("models")
    if not root.is_dir():
        return []
    models: list[dict] = []
    for version_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        weights_dir = version_dir / "weights"
        weights = []
        if weights_dir.is_dir():
            for f in sorted(weights_dir.iterdir()):
                if f.suffix.lower() not in (".pt", ".onnx"):  # 只认这两种权重后缀
                    continue
                weights.append(
                    {
                        "name": f.name,
                        "path": f.relative_to(ROOT).as_posix(),
                        "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                        "modified": _iso(f.stat().st_mtime),
                    }
                )
        meta = _read_json(version_dir / "meta.json")
        if not weights and not meta:
            continue  # 只有 .gitkeep 的空版本目录不展示
        onnx_meta = meta.get("onnx") or {}
        models.append(
            {
                "version": meta.get("version") or version_dir.name,  # meta 缺 version 时退回目录名
                "dir": version_dir.relative_to(ROOT).as_posix(),
                "created_at": meta.get("created_at"),
                "base_weights": meta.get("base_weights"),
                "variant": meta.get("variant"),
                "imgsz": meta.get("imgsz"),
                "metrics_val": meta.get("metrics_val"),
                "onnx": {
                    "head": onnx_meta.get("head"),
                    "output_shape": onnx_meta.get("output_shape"),
                    "exported_at": onnx_meta.get("exported_at"),
                }
                if onnx_meta
                else None,
                "weights": weights,
                "reports": sorted(p.name for p in version_dir.glob("eval_*.md")),  # 评估报告清单
            }
        )
    return models


def _read_json(path: Path) -> dict:
    """读取 JSON 文件；缺失或解析失败返回空 dict（调用方按缺字段降级展示）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _iso(timestamp: float) -> str:
    """Unix 时间戳（秒）转 ISO 时间字符串（精确到秒），用于页面展示文件修改时间。"""
    import datetime

    return datetime.datetime.fromtimestamp(timestamp).isoformat(timespec="seconds")


def hard_examples_summary(settings: Settings) -> dict:
    """难例库概况：按「一级桶 / 二级桶」统计样本数（设计文档 V1.2 5.5 分桶结构）。"""
    root = resolve_path(settings.hard_example_dir)
    buckets: dict[str, dict[str, int]] = {}  # 一级桶名 -> (二级桶名 -> 样本数)
    total = 0
    if root.is_dir():
        for bucket_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            classes: dict[str, int] = {}
            for class_dir in sorted(p for p in bucket_dir.iterdir() if p.is_dir()):
                # 每个难例存一个 json（记录图片与元信息），json 数即样本数
                count = sum(1 for _ in class_dir.glob("*.json"))
                if count:  # 空的二级目录不进统计
                    classes[class_dir.name] = count
                    total += count
            if classes:
                buckets[bucket_dir.name] = classes
    return {"root": str(root), "total": total, "buckets": buckets}


def probe(settings: Settings, catalog: ClassCatalog) -> dict:
    """一次性汇总环境页需要的全部信息。"""
    cfg = train_config()
    return {
        "runtime": {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
            "root": str(ROOT),
            "cwd": str(Path.cwd()),
        },
        "packages": {
            "fastapi": _pkg_version("fastapi"),
            "uvicorn": _pkg_version("uvicorn"),
            "pydantic": _pkg_version("pydantic"),
            "numpy": _pkg_version("numpy"),
            "pillow": _pkg_version("pillow"),
            "torch": _pkg_version("torch"),
            "ultralytics": _pkg_version("ultralytics"),
            "onnxruntime": _pkg_version("onnxruntime"),
            "onnx": _pkg_version("onnx"),
        },
        "gpu": probe_gpu(),
        "dataset": scan_dataset(settings),
        "models": list_models(),
        "hard_examples": hard_examples_summary(settings),
        # 只透传训练相关的一级配置块
        "train_config": {
            key: cfg.get(key)
            for key in ("experiment", "model", "train", "export", "dataset", "eval", "output")
        },
        "server": {
            # backend / model_version / device / imgsz 由接口层用运行中的检测器覆盖，
            # 这里先给配置值做兜底（例如服务尚未就绪时）
            "configured_backend": settings.backend,
            "backend": settings.backend,
            "model_path": settings.model_path,
            "model_version": settings.model_version,
            "device": settings.device,
            "imgsz": settings.inference_image_size,
            "conf_threshold": settings.conf_threshold,
            "iou_threshold": settings.iou_threshold,
            "two_stage": settings.two_stage,
            "crop_pad_ratio": settings.crop_pad_ratio,
            "associate": settings.associate,
            "inference_concurrency": settings.inference_concurrency,
            "hard_example_capture": settings.hard_example_capture,
        },
        "debug": {
            # 脚本任务日志落盘目录与并发上限（语义见 debug_jobs.py）
            "job_dir": str(resolve_path(settings.debug_job_dir)),
            "max_running_jobs": settings.debug_max_running_jobs,
        },
        "classes": [
            {
                "id": c.id,
                "name": c.name,
                "cn_name": c.cn_name,
                "group": c.group,
                "color": list(c.color),
                "stage": c.stage,
            }
            for c in catalog.classes
        ],
        "classes_version": catalog.version,
    }
