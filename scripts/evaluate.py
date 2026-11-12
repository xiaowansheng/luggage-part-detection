"""评估入口：在独立测试集上输出整体与分类别指标（设计文档 6.2 评估指标）。

用法（仓库根目录）：
    python scripts/evaluate.py                       # 默认找最新 models/*/weights/best.pt
    python scripts/evaluate.py --weights models/suitcase-parts-v1/weights/best.pt --split test
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import build_dataset_yaml, find_weights, load_meta, load_yaml, resolve, version_dir  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估行李箱部件检测模型")
    parser.add_argument("--weights", default="", help="权重路径；缺省自动发现最新 best.pt")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--classes", default="configs/classes.yaml")
    parser.add_argument("--split", default="", help="train/val/test；缺省用 config 中 eval.split")
    parser.add_argument(
        "--allow-random-split",
        action="store_true",
        help="文件名无批次前缀时允许随机划分（设计文档 5.3 不推荐）",
    )
    return parser.parse_args()


def validate_class_names(model_names: dict, expected: dict, src: str) -> None:
    """评估权重与当前 classes.yaml 的类别口径必须一致，否则指标按错误类别解读。

    本项目类别体系经历过 V1.5 重排与 V1.6 扩类，旧权重配新类别表评估会
    得到张冠李戴的分类别指标（类别通道错位），必须在评估前拦下。
    """
    if not model_names:
        print(f"[警告] {src} 未携带类别名，无法校验类别口径；指标按当前 classes.yaml 解读")
        return
    if dict(model_names) != expected:
        sys.exit(
            f"权重类别体系与当前 classes.yaml 不一致，评估口径会错位:\n"
            f"  权重: {model_names}\n  配置: {expected}\n"
            "请改用与权重匹配的 classes.yaml（--classes），或按当前类别表重新训练。"
        )


def main() -> None:
    args = parse_args()
    train_cfg = load_yaml(resolve(args.config))
    classes_cfg = load_yaml(resolve(args.classes))

    weights = Path(args.weights) if args.weights else find_weights()
    if weights is None or not Path(weights).exists():
        sys.exit("未找到评估权重，请用 --weights 指定 models/<版本>/weights/best.pt")
    if weights.suffix.lower() != ".pt":
        # find_weights 的 ONNX 回退只用于“没有任何 .pt”的极端情况；评估走
        # ultralytics 训练器，ONNX 无法直接 val，明确拒绝而不是让三方库报错
        sys.exit(f"评估需要 .pt 权重（当前 {weights}）；请先训练或指定 best.pt")

    eval_cfg = train_cfg.get("eval", {})
    split = args.split or eval_cfg.get("split", "test")

    # dataset.yaml（缺失时自动补划分）
    data_yaml = build_dataset_yaml(
        train_cfg, classes_cfg, allow_random_split=args.allow_random_split
    )

    from ultralytics import YOLO

    model = YOLO(str(weights))
    # 类别口径校验：模型类别名/数量必须与当前 classes.yaml 完全一致
    validate_class_names(
        dict(getattr(model, "names", {}) or {}),
        {int(c["id"]): str(c["name"]) for c in classes_cfg["classes"]},
        str(weights),
    )
    meta = load_meta(weights)
    imgsz = int(meta.get("imgsz") or train_cfg["model"].get("imgsz", 1280))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        conf=float(eval_cfg.get("conf", 0.001)),
        iou=float(eval_cfg.get("iou", 0.7)),
    )

    names = model.names
    per_class = {}
    # ap_class_index / p / r / ap50 / ap 一一对应（仅含有样本的类别）
    for row, cid in enumerate(metrics.box.ap_class_index):
        cname = names[int(cid)]
        per_class[cname] = {
            "precision": round(float(metrics.box.p[row]), 4),
            "recall": round(float(metrics.box.r[row]), 4),
            "ap50": round(float(metrics.box.ap50[row]), 4),
            "ap50_95": round(float(metrics.box.ap[row]), 4),
        }

    # 每张图平均耗时（设计文档 6.2：推理延迟指标）
    speed_raw = dict(getattr(metrics, "speed", {}) or {})
    speed = {k: round(float(v), 3) for k, v in speed_raw.items() if isinstance(v, (int, float))}

    targets = eval_cfg.get("targets", {})
    overall_pass = None
    if targets.get("map50"):
        overall_pass = round(float(metrics.box.map50), 4) >= float(targets["map50"])

    def cls_target(cname: str) -> tuple[str, float | None]:
        """返回 (目标线种类, AP@0.5 阈值)；无目标线时 ("", None)。"""
        if cname in targets.get("key_classes", []):
            return "key", float(targets.get("key_classes_min_ap50", 0.85))
        if cname in targets.get("small_classes", []):
            return "small", float(targets.get("small_classes_min_ap50", 0.75))
        return "", None

    cn_names = {c["name"]: c.get("cn_name", c["name"]) for c in classes_cfg["classes"]}
    lines = [
        f"# 评估报告 {version_dir(Path(weights)).name} @ {split}",
        "",
        f"- 权重: `{Path(weights).relative_to(resolve('.'))}`",
        f"- 时间: {datetime.now().isoformat(timespec='seconds')}",
        f"- 整体 mAP@0.5: **{metrics.box.map50:.4f}**"
        + (f"（目标 >= {targets['map50']}，{'达标' if overall_pass else '未达标'}）" if targets.get("map50") else ""),
        f"- 整体 mAP@0.5:0.95: {metrics.box.map:.4f}",
        f"- 平均耗时（毫秒/张）: {speed if speed else '未知'}",
        "",
        "| 类别 | 中文 | Precision | Recall | AP@0.5 | AP@0.5:0.95 | 目标 | 是否达标 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cname, m in sorted(per_class.items(), key=lambda kv: -kv[1]["ap50"]):
        kind, threshold = cls_target(cname)
        ok = threshold is not None and m["ap50"] >= threshold
        target_text = f"{kind}>={threshold:.2f}" if threshold is not None else "-"
        mark = "✅" if ok else "❌" if threshold is not None else "-"
        lines.append(
            f"| {cname} | {cn_names.get(cname, '')} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['ap50']:.4f} | {m['ap50_95']:.4f} | {target_text} | {mark} |"
        )
    missing = [c["name"] for c in classes_cfg["classes"] if c["name"] not in per_class]
    if missing:
        lines += ["", f"> ⚠️ 测试集中没有这些类别的样本，无法评估: {', '.join(missing)}"]

    report_md = "\n".join(lines) + "\n"
    out_dir = version_dir(Path(weights))
    (out_dir / f"eval_{split}.md").write_text(report_md, encoding="utf-8")
    (out_dir / f"eval_{split}.json").write_text(
        json.dumps(
            {
                "version": meta.get("version") or out_dir.name,
                "split": split,
                "weights": str(weights),
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "overall": {
                    "mAP50": round(float(metrics.box.map50), 4),
                    "mAP50_95": round(float(metrics.box.map), 4),
                    "target_map50": targets.get("map50"),
                    "target_pass": overall_pass,
                },
                "speed_ms_per_image": speed,
                "per_class": per_class,
                "classes_without_samples": missing,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(report_md)
    print(f"[完成] 报告已保存: {out_dir / f'eval_{split}.md'}")


if __name__ == "__main__":
    main()
