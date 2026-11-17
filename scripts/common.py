"""训练/评估/导出脚本的公共工具。

约定脚本都从仓库根目录运行：python scripts/train.py ...
"""
from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

import yaml

# 仓库根目录（scripts/ 的上一级）：配置里的相对路径与产物目录都以此为基准
ROOT = Path(__file__).resolve().parent.parent
# 把根目录插到 sys.path 最前，脚本才能直接 import app.* 与本目录模块
sys.path.insert(0, str(ROOT))

# 转发 meta 读写工具：各脚本统一从 common 导入；本文件未直接使用这三个名字，
# F401 是转发的固有形态故显式豁免（E402：sys.path 注入须先于 app.* 导入）
from app.utils.model_meta import load_meta, save_meta, version_dir  # noqa: E402, F401

# 支持的图片扩展名（比较时统一转小写）；数据划分时用它识别待划分图片
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yaml(path: Path) -> dict:
    """读取 YAML 配置文件并解析为 dict；文件不存在时直接退出（前置条件缺失，无法继续）。"""
    if not path.exists():
        sys.exit(f"配置文件不存在: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(path: str | Path) -> Path:
    """把路径规整为绝对路径：相对路径一律相对仓库根目录（约定脚本从根目录运行）。

    配置与命令行里的相对路径（configs/、models/、datasets/ 等）统一在这里
    拼上 ROOT，避免各脚本自行拼接导致基准不一致；绝对路径原样返回。
    """
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def find_weights(prefer: str = "best.pt") -> Path | None:
    """按修改时间找最新的模型版本目录下的权重。

    只在完全找不到 prefer 指定的 .pt 时才回退 model.onnx：导出后 ONNX 必然
    比 best.pt 新，混在同一候选池里按 mtime 取最新，会让 evaluate / export 的
    默认权重被最近一次导出的 ONNX 劫持（export 只认 .pt；evaluate 想评的
    是 best.pt 的精度，静默评到旧 ONNX 会得出错误结论）。
    """
    # 候选池：所有版本目录的 weights/ 子目录（models/<版本>/weights/）
    candidates = sorted(ROOT.glob("models/*/weights"))
    # 多版本并存时取 mtime 最新的一个（默认用最近一次训练的产物）
    hits = [d / prefer for d in candidates if (d / prefer).exists()]
    if hits:
        return max(hits, key=lambda p: p.stat().st_mtime)
    if prefer.endswith(".pt"):
        onnx_hits = [d / "model.onnx" for d in candidates if (d / "model.onnx").exists()]
        if onnx_hits:
            return max(onnx_hits, key=lambda p: p.stat().st_mtime)
    return None


# ---------------------------------------------------------------------------
# 数据集划分与 dataset.yaml
# ---------------------------------------------------------------------------

def _batch_key(stem: str) -> str:
    """拍摄批次/来源分组键：取第一个 _ 或 - 之前的片段（设计文档 5.3 数据划分建议）。"""
    # 文件名以 _ 或 - 开头时切出空串，回退为整个文件名（该文件自成一组）
    return stem.split("_")[0].split("-")[0] or stem


def _warn_if_unsplit_images(images_dir: Path, flat_images: list[Path]) -> None:
    """已划分后，扁平目录里新出现的图片会被既有划分静默忽略——必须提醒。

    划分是「拷贝而非移动」，扁平原文件会一直留在 images/ 根下，因此判断
    「新增」的依据是同名文件是否已出现在某个 split 子目录，而不是目录非空。
    """
    # 三个 split 子目录已有文件名的并集：判断「是否新增」的基准
    split_names = {
        p.name
        for split in ("train", "val", "test")
        for p in (images_dir / split).glob("*")
        if p.is_file()
    }
    # 扁平目录里有、但任何 split 都没收编过的文件 = 未参与划分的新图片
    new_images = [p for p in flat_images if p.name not in split_names]
    if not new_images:
        return
    sample = ", ".join(p.name for p in new_images[:3])
    print(
        f"[警告] 检测到 {len(new_images)} 张未划分的新图片（如 {sample}），"
        "本次仍使用既有 train/val/test 划分，新图片不参与训练与评估。\n"
        "        要并入新数据：确认文件名带批次前缀后，删除 images/ 与 labels/ 下的\n"
        "        train|val|test 子目录并重跑（会按批次重新划分全部图片）。"
    )


def split_dataset_if_needed(ds_cfg: dict, seed: int, allow_random_split: bool = False) -> dict[str, int]:
    """images/ labels/ 下是扁平文件时，按批次分组划分 train/val/test（拷贝而非移动）。

    文件名无法识别批次前缀时默认退出（设计文档 5.3：不要简单随机拆分相邻帧，
    否则评估结果偏乐观）；显式传入 allow_random_split=True 才退化为随机划分。
    """
    images_dir = resolve(ds_cfg.get("root", "datasets")) / ds_cfg.get("images_dir", "images")
    labels_dir = resolve(ds_cfg.get("root", "datasets")) / ds_cfg.get("labels_dir", "labels")

    # 扁平目录下的待划分图片（按文件名排序，保证同样输入下划分结果可复现）
    flat_images = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    ) if images_dir.exists() else []

    if (images_dir / "train").is_dir() and any(images_dir.glob("train/*")):
        counts = {s: len(list(images_dir.glob(f"{s}/*"))) for s in ("train", "val", "test")}
        # 批次前缀划分只在首次生效：之后新增到扁平目录的图片会被静默忽略，必须提醒
        _warn_if_unsplit_images(images_dir, flat_images)
        return counts

    if not flat_images:
        sys.exit(
            f"未找到图片：请先把 RGB 图片放入 {images_dir}\\（YOLO TXT 标签放 {labels_dir}\\），"
            "或自行创建 images/train|val|test 结构。"
        )

    # 按批次前缀分组：同批次帧必须整体进同一 split，防止相邻帧同时进入训练与测试集（设计文档 5.3）
    groups: dict[str, list[Path]] = {}
    for img in flat_images:
        groups.setdefault(_batch_key(img.stem), []).append(img)
    # 先排序再交给固定种子的 RNG 打乱：同样本输入下，划分结果只由 split_seed 决定
    keys = sorted(groups)
    if len(keys) == len(flat_images):
        if not allow_random_split:
            sys.exit(
                "无法从文件名识别拍摄批次（期望 batch01_img0001.jpg 这类命名），"
                "简单随机拆分会让相似帧同时进入训练集与测试集、评估偏乐观（设计文档 5.3）。\n"
                "解决办法：1) 按 <批次>_<序号> 重命名后重试；2) 自行创建 images/train|val|test；"
                "3) 确认数据无相邻帧问题时加 --allow-random-split。"
            )
        print("[警告] 数据无批次前缀且已显式允许，退化为随机划分，评估结果可能偏乐观")

    # 独立 RNG 实例：只影响这里的打乱，不污染全局 random 状态
    rng = random.Random(seed)
    rng.shuffle(keys)
    # 划分比例 [train, val, test]，缺省 8:1:1；test 占比不参与计算，剩余批次全归 test
    r_train, r_val, _ = ds_cfg.get("split_ratio", [0.8, 0.1, 0.1])
    # train 至少 1 个批次；val 仅在批次 >1 时保证至少 1 个（单批次时允许缺 val）
    n_train = max(1, round(len(keys) * r_train))
    n_val = max(1 if len(keys) > 1 else 0, round(len(keys) * r_val))
    # 依次切分：前 n_train 组 train，接着 n_val 组 val，其余全部 test
    assignment = {}
    for i, k in enumerate(keys):
        assignment[k] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    counts = {"train": 0, "val": 0, "test": 0}
    for k, imgs in groups.items():
        split = assignment[k]
        (images_dir / split).mkdir(parents=True, exist_ok=True)
        (labels_dir / split).mkdir(parents=True, exist_ok=True)
        for img in imgs:
            # 拷贝而非移动：扁平原文件保留，_warn_if_unsplit_images 才能靠
            # 「同名文件是否已进 split 子目录」识别后续新增
            shutil.copy2(img, images_dir / split / img.name)
            # 与图片同名的 YOLO TXT 标注
            label = labels_dir / (img.stem + ".txt")
            target = labels_dir / split / (img.stem + ".txt")
            if label.exists():
                shutil.copy2(label, target)
            elif not target.exists():
                target.write_text("", encoding="utf-8")  # 无标注 => 背景图
            counts[split] += 1

    print(
        f"[数据划分] 按批次分组 {len(keys)} 组 -> "
        f"train={counts['train']} val={counts['val']} test={counts['test']}"
    )
    return counts


def build_dataset_yaml(
    train_cfg: dict,
    classes_cfg: dict,
    allow_random_split: bool = False,
) -> Path:
    """确保划分完成并生成 ultralytics 需要的 datasets/dataset.yaml。"""
    # 实验名：决定 models/<实验名>/ 产物目录与 meta.json 的 version
    exp = train_cfg["experiment"]["name"]
    ds_cfg = train_cfg["dataset"]
    counts = split_dataset_if_needed(
        ds_cfg, ds_cfg.get("split_seed", 42), allow_random_split=allow_random_split
    )

    if counts.get("train", 0) == 0 or counts.get("val", 0) == 0:
        sys.exit("train/val 划分为空，无法训练：请补充数据或调整 split_ratio")

    if counts.get("test", 0) == 0:
        # 按批次分组时，批次数不足会让 8:1:1 分不出 test（实测至少需要 8 个批次）。
        # 不阻断训练，但评估阶段会无数据可用，必须提前说清楚。
        print(
            "[警告] test 划分为空：训练可以继续，但 evaluate.py --split test 将无数据可用。\n"
            "        按批次分组时 8:1:1 至少需要 8 个批次才能分出 test；"
            "批次不够就手工把整批移入 images/test 与 labels/test。"
        )

    root = resolve(ds_cfg.get("root", "datasets"))
    # id -> 类别名映射：ultralytics 按 class id 对号入座，顺序即输出通道顺序
    names = {c["id"]: c["name"] for c in classes_cfg["classes"]}
    # Windows 路径统一成正斜杠，避免 YAML 转义与跨平台差异
    data = {
        "path": str(root).replace("\\", "/"),
        "train": f"{ds_cfg.get('images_dir', 'images')}/train",
        "val": f"{ds_cfg.get('images_dir', 'images')}/val",
        "test": f"{ds_cfg.get('images_dir', 'images')}/test",
        "names": names,
    }
    out = root / "dataset.yaml"
    out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"[数据集] dataset.yaml 已生成: {out} (train={counts['train']}, val={counts['val']}, test={counts.get('test', 0)})")
    print(f"[数据集] 实验版本: {exp}, 类别数: {len(names)}")
    return out
