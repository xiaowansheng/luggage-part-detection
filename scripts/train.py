"""训练入口：迁移学习训练行李箱部件检测模型（设计文档 6.1 训练流程）。

用法（仓库根目录）：
    python scripts/train.py --config configs/train.yaml --classes configs/classes.yaml
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import build_dataset_yaml, load_yaml, resolve, save_meta  # noqa: E402

# 官方规模权重名（yolo26n / yolo26s …）：文件名即模型规模，可与 variant 交叉校验
_SCALE_WEIGHT = re.compile(r"yolo\d+[nsmlx]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练行李箱部件检测模型")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--classes", default="configs/classes.yaml")
    parser.add_argument("--resume", action="store_true", help="从上次中断处继续训练")
    parser.add_argument(
        "--allow-random-split",
        action="store_true",
        help="文件名无批次前缀时允许随机划分（设计文档 5.3 不推荐，评估可能偏乐观）",
    )
    # 调试用覆盖项（页面「调试台」触发时可只跑 1~2 个 epoch 验证链路，不改仓库配置）
    parser.add_argument("--epochs", type=int, default=0, help="覆盖 train.epochs；0 = 用配置")
    parser.add_argument("--batch", type=int, default=0, help="覆盖 train.batch；0 = 用配置")
    parser.add_argument("--imgsz", type=int, default=0, help="覆盖 model.imgsz；0 = 用配置")
    parser.add_argument(
        "--device", default="", help="覆盖 train.device（auto / cpu / cuda:0 / 0）；空 = 用配置"
    )
    return parser.parse_args()


def resolve_base_weights(exp_cfg: dict, model_cfg: dict) -> tuple[str, str]:
    """解析预训练权重与模型规模，保证两者一致、meta.json 记录可信。

    优先级：experiment.base_weights > 由 model.variant 推导（<variant>.pt）。
    仓库根目录的官方规模权重（yolo26n.pt 这类）以文件名表示规模，与 variant
    不一致时直接退出——只改一项会让「以为换了规模、实际仍在训旧权重」静默发生。
    自定义权重（如 yolo26n-objv1-150.pt 或 models/ 下的 best.pt）不强校验文件名，
    但必须显式给 variant，否则 meta.json 无法记录训练所用规模。
    """
    base = str(exp_cfg.get("base_weights") or "").strip()
    variant = str(model_cfg.get("variant") or "").strip()

    if not base:
        if not variant:
            sys.exit(
                "配置缺少预训练权重：请在 configs/train.yaml 填写 "
                "experiment.base_weights 或 model.variant（二者至少一项）"
            )
        base = f"{variant}.pt"

    path = Path(base)
    is_scale_weight = path.parent == Path(".") and _SCALE_WEIGHT.fullmatch(path.stem)
    if is_scale_weight:
        if variant and variant != path.stem:
            sys.exit(
                f"配置不一致：model.variant={variant} 与 experiment.base_weights={base} 不匹配。\n"
                f"实际加载的是 {base}（规模 {path.stem}）。请把两者改成同一规模，"
                "或删除 base_weights 由 variant 自动推导。"
            )
        variant = path.stem
    elif not variant:
        sys.exit(
            f"使用自定义权重 {base} 时必须显式填写 model.variant（如 yolo26n），"
            "以便 meta.json 记录训练所用规模"
        )
    return base, variant


# 由 train.py 接管的训练参数：写进 yaml 会绕过数据集与产物目录的一致性约束
_RESERVED_TRAIN_KEYS = frozenset(
    {"data", "project", "name", "exist_ok", "resume", "model", "task", "mode", "cfg"}
)


def _legal_train_keys() -> set[str] | None:
    """ultralytics 的合法训练参数集合；导入失败时返回 None 表示跳过校验。"""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except Exception:
        return None
    return set(DEFAULT_CFG_DICT)


def collect_train_kwargs(tcfg: dict, aug: dict | None = None) -> dict:
    """把 train / augmentation 两段合并成 model.train() 的 kwargs。

    校验规则（避免「配了却没生效」这类静默故障）：
    - 键名必须是 ultralytics 合法训练参数，否则退出并列出非法项——拼错不会静默忽略；
    - 键名不得是脚本接管的项（data/project/name/exist_ok/resume 等），这些由 train.py
      按 experiment.name 与生成的 dataset.yaml 决定；
    - 两段重名时以 augmentation 为准（分组更具体）。

    device 允许写 auto / 留空，规整成 None 交给 ultralytics 自动选择。
    数值类型不做转换：yaml 里应写数字而非字符串，类型不符由 ultralytics 自己报错。
    """
    merged = {**tcfg, **(aug or {})}

    legal = _legal_train_keys()
    if legal is None:
        print("[警告] 未安装 ultralytics，跳过训练参数名校验")
    else:
        reserved = sorted(set(merged) & _RESERVED_TRAIN_KEYS)
        if reserved:
            sys.exit(
                f"train/augmentation 段出现由脚本接管的参数: {', '.join(reserved)}\n"
                "这些值由 train.py 按 experiment.name 与 dataset.yaml 生成，"
                "写进配置会绕过产物目录与数据集的一致性约束，请删除。"
            )
        unknown = sorted(set(merged) - legal)
        if unknown:
            sys.exit(
                f"未知的训练参数: {', '.join(unknown)}\n"
                "参数名必须是 ultralytics 合法键（epochs / lr0 / weight_decay / cos_lr …），"
                "拼错不会生效。查看全集：\n"
                '  python -c "from ultralytics.cfg import DEFAULT_CFG_DICT as D; '
                'print(sorted(D))"'
            )

    if "device" in merged:
        device = merged["device"]
        merged["device"] = None if device in ("auto", "") or device is None else device

    # yaml 里写 `mixup:` 留空等价于不配置，不把 None 传给 ultralytics；
    # 键名校验在过滤之前做，空值的拼写错误同样要报出来。device 的 None 是合法语义，保留。
    return {k: v for k, v in merged.items() if v is not None or k == "device"}


def main() -> None:
    args = parse_args()
    train_cfg = load_yaml(resolve(args.config))
    classes_cfg = load_yaml(resolve(args.classes))

    exp = train_cfg["experiment"]["name"]
    model_cfg = train_cfg["model"]
    # 预训练权重与模型规模必须一致：base_weights 缺省时由 variant 推导
    base_weights, variant = resolve_base_weights(train_cfg["experiment"], model_cfg)
    tcfg = train_cfg["train"]
    aug = dict(train_cfg.get("augmentation") or {})
    # imgsz 属于 model 段：两处都能配会造成「改了没生效」的歧义
    if "imgsz" in tcfg or "imgsz" in aug:
        sys.exit("imgsz 属于 model 段（model.imgsz），不要在 train/augmentation 段重复配置")
    out_dir = resolve(train_cfg.get("output", {}).get("dir", "models")) / exp
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[模型] 预训练权重: {base_weights}（规模 {variant}）")

    # 1. 数据划分 + dataset.yaml（设计文档 6.1 步骤 1~3）
    data_yaml = build_dataset_yaml(train_cfg, classes_cfg, allow_random_split=args.allow_random_split)

    # 2. 加载 COCO 预训练权重做迁移学习（设计文档 6.1 步骤 4）
    from ultralytics import YOLO

    try:
        model = YOLO(base_weights)
    except Exception as exc:
        sys.exit(
            f"加载预训练权重失败: {exc}\n"
            f"若是下载失败，请手动将 {base_weights} 放到仓库根目录后重试。"
        )

    # 3. 训练（设计文档 6.1 步骤 5：在验证集上调参由 ultralytics 早停/最优权重机制承接）
    # 命令行覆盖（调试台用）：只影响本次运行，并写进 meta.json 保证产物可追溯
    epochs = args.epochs or int(tcfg.get("epochs", 100))
    batch = args.batch or int(tcfg.get("batch", 16))
    imgsz = args.imgsz or int(model_cfg.get("imgsz", 1280))
    device_name = args.device or str(tcfg.get("device") or "auto")
    if args.epochs or args.batch or args.imgsz or args.device:
        print(
            f"[覆盖] epochs={epochs} batch={batch} imgsz={imgsz} device={device_name}"
            "（命令行覆盖，configs/train.yaml 未改动）"
        )

    # train / augmentation 两段的参数全量透传给 ultralytics（键名启动时已校验）
    train_kwargs = collect_train_kwargs({**tcfg, "epochs": epochs, "batch": batch}, aug)
    train_kwargs.update(
        imgsz=imgsz,
        device=None if device_name in ("auto", "") else device_name,
    )

    model.train(
        data=str(data_yaml),
        project=str(resolve(train_cfg.get("output", {}).get("dir", "models"))),
        name=exp,
        exist_ok=True,
        resume=bool(args.resume),
        **train_kwargs,
    )

    best_path = out_dir / "weights" / "best.pt"
    if not best_path.exists():
        sys.exit(f"训练结束但未找到最优权重: {best_path}")

    # 4. 验证集指标（设计文档 6.1 步骤 6~7：保存最佳模型、类别映射、配置与评估报告）
    best = YOLO(str(best_path))
    # imgsz 必须与训练一致：ultralytics 的 val 默认 640，不显式传入会低估 1,280 训练的结果
    metrics = best.val(data=str(data_yaml), split="val", imgsz=imgsz)

    save_meta(
        best_path,
        {
            "version": exp,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "base_weights": base_weights,
            "variant": variant,
            "imgsz": imgsz,
            "train_args": {
                "epochs": epochs,
                "batch": batch,
                "device": device_name,
                "resume": bool(args.resume),
                # 调试台可用命令行覆盖部分超参：记录是否覆盖过，避免产物无法复现
                "cli_override": bool(args.epochs or args.batch or args.imgsz or args.device),
            },
            "conf": 0.25,
            "iou": 0.7,
            "classes": [{"id": c["id"], "name": c["name"]} for c in classes_cfg["classes"]],
            "classes_file": args.classes,
            "metrics_val": {
                "mAP50": round(float(metrics.box.map50), 4),
                "mAP50_95": round(float(metrics.box.map), 4),
            },
            "weights": {
                "best": "weights/best.pt",
                "last": "weights/last.pt" if (out_dir / "weights" / "last.pt").exists() else None,
            },
        },
    )

    # 配置快照随版本入库，保证可复现
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(exist_ok=True)
    shutil.copy2(resolve(args.config), cfg_dir / "train.yaml")
    shutil.copy2(resolve(args.classes), cfg_dir / "classes.yaml")

    print(
        f"\n[完成] 最佳权重: {best_path}\n"
        f"        验证集 mAP50={round(float(metrics.box.map50), 4)} "
        f"mAP50-95={round(float(metrics.box.map), 4)}\n"
        f"        下一步: python scripts/evaluate.py --split test"
    )


if __name__ == "__main__":
    main()
