"""训练入口：迁移学习训练行李箱部件检测模型（设计文档 6.1 训练流程）。

用法（仓库根目录）：
    python scripts/train.py --config configs/train.yaml --classes configs/classes.yaml
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import build_dataset_yaml, load_meta, load_yaml, resolve, save_meta  # noqa: E402

# 官方规模权重名（yolo26n / yolo26s …）：文件名即模型规模，可与 variant 交叉校验
_SCALE_WEIGHT = re.compile(r"yolo\d+[nsmlx]")


def parse_args() -> argparse.Namespace:
    """解析训练命令行参数：配置路径、续训开关与调试用覆盖项。

    覆盖项取值语义：--epochs/--batch/--imgsz 传 0、--device 传空串表示
    「用配置文件值」；只有真正传入的覆盖项才会打印生效值，
    并在 meta.json 的 train_args.cli_override 留痕。
    """
    parser = argparse.ArgumentParser(description="训练行李箱部件检测模型")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--classes", default="configs/classes.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从本实验的 models/<实验名>/weights/last.pt 继续训练（不能与 --epochs 同用）",
    )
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
    # 只有根目录下的官方规模权重（yolo26n.pt 这类，文件名即规模）才强校验与
    # variant 的一致性；自定义权重文件名不含规模语义，不强校验
    is_scale_weight = path.parent == Path(".") and _SCALE_WEIGHT.fullmatch(path.stem)
    if is_scale_weight:
        if variant and variant != path.stem:
            sys.exit(
                f"配置不一致：model.variant={variant} 与 experiment.base_weights={base} 不匹配。\n"
                f"实际加载的是 {base}（规模 {path.stem}）。请把两者改成同一规模，"
                "或删除 base_weights 由 variant 自动推导。"
            )
        # 官方规模权重以文件名为准回写 variant，保证 meta.json 记录一致
        variant = path.stem
    elif not variant:
        sys.exit(
            f"使用自定义权重 {base} 时必须显式填写 model.variant（如 yolo26n），"
            "以便 meta.json 记录训练所用规模"
        )
    return base, variant


def _clear_stale_artifacts(out_dir: Path) -> None:
    """清理上一轮训练遗留的导出产物（旧 model.onnx、meta 的 onnx 记录、评估报告）。

    重训同名实验后，旧 ONNX 与新 best.pt 不再对应；服务端 auto 后端优先加载
    ONNX，残留文件会让线上继续服务旧模型、评估报告张冠李戴。删除失败
    （如被正在运行的服务占用）只警告不阻断训练。

    调用时机在训练与验证成功之后：本轮训练中途失败时保留上一轮可用的
    ONNX/评估报告，避免线上模型被“半成品”训练直接废掉。
    """
    removed: list[str] = []  # 成功删除的条目（相对版本目录），最后统一打印
    # model.onnx 是 export_model 的标准产物；best.onnx 是 discover_model_file
    # 也认可的兼容名（失败导出/历史版本可能残留），两者都必须清掉
    for name in ("model.onnx", "best.onnx"):
        onnx_file = out_dir / "weights" / name
        if not onnx_file.exists():
            continue
        try:
            onnx_file.unlink()
            removed.append(f"weights/{name}")
        except OSError as exc:
            print(
                f"[警告] 旧 ONNX 无法删除（可能被正在运行的服务占用）: {onnx_file} ({exc})\n"
                "        请在训练结束后手动删除，否则服务端 auto 后端会继续加载旧模型。"
            )
    for pattern in ("eval_*.md", "eval_*.json"):
        for p in out_dir.glob(pattern):
            try:
                p.unlink()
                removed.append(p.name)
            except OSError as exc:
                print(f"[警告] 无法删除旧评估报告 {p}: {exc}")
    # save_meta 只做浅合并，不会清理旧键；onnx 记录必须显式剔除
    meta_file = out_dir / "meta.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.pop("onnx", None) is not None:
                meta_file.write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                removed.append("meta.json:onnx 记录")
        except Exception as exc:
            print(f"[警告] 清理 meta.json 的 onnx 记录失败: {exc}")
    if removed:
        print(f"[清理] 已移除上一轮的旧导出产物: {', '.join(removed)}")


def resolve_load_weights(base_weights: str, out_dir: Path, resume: bool) -> str:
    """决定本次训练实际加载的权重文件。

    续训必须从本实验的 weights/last.pt 加载，不能拿 base_weights 顶替：
    ultralytics 在 Model.train() 里把 self.ckpt_path 当作断点路径
    （engine/model.py：`args["resume"] = self.ckpt_path`），check_resume 随后用该文件的
    train_args 整体替换训练参数（含 project / name / epochs）。拿 yolo26m.pt 这类预训练
    权重续训，会按它自带的 project=YOLO26 另建目录，并在 resume_training 里因
    epoch=-1 断言「已训完，无法续训」。
    """
    if not resume:
        return base_weights
    last_path = out_dir / "weights" / "last.pt"  # 上一轮训练写出的断点文件
    if not last_path.exists():
        sys.exit(
            f"--resume 需要断点权重，但未找到: {last_path}\n"
            "续训只续同一个实验：确认 experiment.name 与中断时一致，"
            "或去掉 --resume 从头训练。"
        )
    return str(last_path)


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
    # 同名键以 augmentation 为准（dict 合并时后写覆盖先写，见 docstring）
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
    """训练主流程：参数校验 -> 数据划分 -> 迁移学习训练 -> 验证集评估 -> 产物落盘。

    落盘副作用：dataset.yaml、models/<实验名>/weights/{best,last}.pt、meta.json
    与 configs/ 配置快照；训练与验证都成功后才清理上一轮导出产物
    （见 _clear_stale_artifacts），中途失败时保留旧 ONNX 供线上继续服务。
    """
    args = parse_args()
    # 续训的轮次以断点为准（epochs 不在 ultralytics 的 resume 可覆盖白名单里），
    # 同时给 --epochs 会让「明明传了覆盖却没生效」，直接拒绝
    if args.resume and args.epochs:
        sys.exit(
            "--resume 与 --epochs 不能同时使用：续训沿用断点里的轮次，"
            "ultralytics 只允许覆盖 imgsz / batch / device / workers / patience 等少数参数。\n"
            "要改轮次请换 experiment.name 新建实验。"
        )
    train_cfg = load_yaml(resolve(args.config))
    classes_cfg = load_yaml(resolve(args.classes))

    # 实验名：决定 models/<实验名>/ 产物目录与 meta.json 的 version
    exp = train_cfg["experiment"]["name"]
    model_cfg = train_cfg["model"]
    # 预训练权重与模型规模必须一致：base_weights 缺省时由 variant 推导
    base_weights, variant = resolve_base_weights(train_cfg["experiment"], model_cfg)
    tcfg = train_cfg["train"]  # train 段超参，与 augmentation 段合并后全量透传
    aug = dict(train_cfg.get("augmentation") or {})  # 增强参数段；缺省空 dict
    # imgsz 属于 model 段：两处都能配会造成「改了没生效」的歧义
    if "imgsz" in tcfg or "imgsz" in aug:
        sys.exit("imgsz 属于 model 段（model.imgsz），不要在 train/augmentation 段重复配置")
    out_dir = resolve(train_cfg.get("output", {}).get("dir", "models")) / exp  # 本实验产物根目录

    # 续训必须从本实验的 last.pt 加载（见 resolve_load_weights 的说明）
    load_weights = resolve_load_weights(base_weights, out_dir, args.resume)
    if args.resume:
        # 续训不读预训练权重，但 meta.json 的溯源要沿用原实验：save_meta 是
        # existing.update(meta)，直接用当前配置会改写历史记录。
        # 中断于首轮时还没有 meta.json，退回当前配置——那本来就是同一次实验。
        prev_meta = load_meta(Path(load_weights))
        prev_variant = str(prev_meta.get("variant") or "")
        prev_base = str(prev_meta.get("base_weights") or "")
        if prev_variant and variant and prev_variant != variant:
            sys.exit(
                f"配置与断点规模不一致：model.variant={variant}，"
                f"但断点 {load_weights} 属于 {prev_variant} 实验。\n"
                "续训沿用断点里的模型结构，改配置的规模不会生效，请改回原规模。"
            )
        if prev_base and base_weights and prev_base != base_weights:
            # 续训根本不加载预训练权重，改了也不会生效；不提示就成了静默失败
            print(
                f"[警告] 续训不加载预训练权重，配置里的 base_weights={base_weights} 不生效，"
                f"meta.json 沿用断点来源 {prev_base}"
            )
        base_weights = prev_base or base_weights
        variant = prev_variant or variant
        print(f"[模型] 继续训练，断点权重: {load_weights}（规模 {variant}）")
    else:
        print(f"[模型] 预训练权重: {load_weights}（规模 {variant}）")

    # 目录在断点校验之后再建：--resume 找不到 last.pt 时不留空目录
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 数据划分 + dataset.yaml（设计文档 6.1 步骤 1~3）
    data_yaml = build_dataset_yaml(train_cfg, classes_cfg, allow_random_split=args.allow_random_split)

    # 2. 加载 COCO 预训练权重做迁移学习（设计文档 6.1 步骤 4）；续训时加载断点
    from ultralytics import YOLO

    try:
        model = YOLO(load_weights)
    except Exception as exc:
        hint = (
            f"断点权重可能已损坏，无法续训: {load_weights}"
            if args.resume
            else f"若是下载失败，请手动将 {load_weights} 放到仓库根目录后重试。"
        )
        sys.exit(f"加载权重失败: {exc}\n{hint}")

    # 续训不会重建检测头，类别数与类别名都必须与断点一致，否则标签 id 会被
    # 静默按新类别解释（V1.5 重排/V1.6 扩类都踩过这个坑）
    if args.resume:
        # 检测头类别数（nc 取不到按 0 处理 = 跳过校验）
        ckpt_nc = int(getattr(model.model, "nc", 0) or 0)
        expected_nc = len(classes_cfg["classes"])
        if ckpt_nc and ckpt_nc != expected_nc:
            sys.exit(
                f"类别数与断点不一致：断点 {ckpt_nc} 类，classes.yaml 有 {expected_nc} 类。\n"
                "续训不重建检测头，改类别请换 experiment.name 重新训练。"
            )
        # 断点携带的 id -> 类别名映射，必须与 classes.yaml 完全一致
        ckpt_names = dict(getattr(model, "names", {}) or {})
        expected_names = {int(c["id"]): str(c["name"]) for c in classes_cfg["classes"]}
        if ckpt_names and ckpt_names != expected_names:
            sys.exit(
                "类别名与断点不一致：续训不重建检测头，标签 id 会被按新类别错误解释。\n"
                f"  断点: {ckpt_names}\n  配置: {expected_names}\n"
                "请改用与断点匹配的 classes.yaml，或换 experiment.name 重新训练。"
            )

    # 3. 训练（设计文档 6.1 步骤 5：在验证集上调参由 ultralytics 早停/最优权重机制承接）
    # 命令行覆盖（调试台用）：只影响本次运行，并写进 meta.json 保证产物可追溯
    epochs = args.epochs or int(tcfg.get("epochs", 100))  # 0 = 用配置（缺省 100 轮）
    batch = args.batch or int(tcfg.get("batch", 16))  # 0 = 用配置（缺省 16）
    imgsz = args.imgsz or int(model_cfg.get("imgsz", 1280))  # 0 = 用配置（缺省 1280 像素）
    device_name = args.device or str(tcfg.get("device") or "auto")  # 空串 = 用配置，再缺省 auto
    # 只打印真正被覆盖的项：续训时 epochs 由断点决定，混在里面会让人以为改动了轮次
    overrides = [
        f"{key}={value}"
        for key, value, given in (
            ("epochs", epochs, args.epochs),
            ("batch", batch, args.batch),
            ("imgsz", imgsz, args.imgsz),
            ("device", device_name, args.device),
        )
        if given
    ]
    if overrides:
        print(f"[覆盖] {' '.join(overrides)}（命令行覆盖，configs/train.yaml 未改动）")

    # train / augmentation 两段的参数全量透传给 ultralytics（键名启动时已校验）
    train_kwargs = collect_train_kwargs({**tcfg, "epochs": epochs, "batch": batch}, aug)
    # imgsz / device 不在 train 段校验范围，最后统一覆盖：
    # 优先级 命令行 > train.device > auto（auto 规整为 None 交给 ultralytics 自选）
    train_kwargs.update(
        imgsz=imgsz,
        device=None if device_name in ("auto", "") else device_name,
    )

    # data/project/name/exist_ok/resume 由脚本按约定接管（见 _RESERVED_TRAIN_KEYS），
    # 其余超参来自 train/augmentation 段全量透传
    model.train(
        data=str(data_yaml),
        project=str(resolve(train_cfg.get("output", {}).get("dir", "models"))),
        name=exp,
        exist_ok=True,
        resume=bool(args.resume),
        **train_kwargs,
    )

    # resume 时 ultralytics 以断点里的 epochs 为准（epochs 不在可覆盖白名单里），
    # meta 记录实际轮次，否则改过配置后续训会写出错误的轮次
    epochs = int(getattr(model.trainer, "epochs", epochs))

    best_path = out_dir / "weights" / "best.pt"
    if not best_path.exists():
        sys.exit(f"训练结束但未找到最优权重: {best_path}")

    # 4. 验证集指标（设计文档 6.1 步骤 6~7：保存最佳模型、类别映射、配置与评估报告）
    best = YOLO(str(best_path))
    # imgsz 必须与训练一致：ultralytics 的 val 默认 640，不显式传入会低估 1,280 训练的结果
    metrics = best.val(data=str(data_yaml), split="val", imgsz=imgsz)

    # 训练与验证都成功后才清理上一轮旧产物：中途失败（数据/环境问题）时
    # 保留旧 ONNX 与评估报告，线上仍可继续服务上一版模型
    _clear_stale_artifacts(out_dir)

    save_meta(
        best_path,
        {
            "version": exp,  # 与版本目录同名，服务端据此展示/定位
            "created_at": datetime.now().isoformat(timespec="seconds"),  # 秒级 ISO 时间
            "base_weights": base_weights,  # 溯源：实际加载的预训练权重（续训沿用断点记录）
            "variant": variant,  # 模型规模（yolo26n/s/m…）
            "imgsz": imgsz,  # 训练分辨率（像素），评估/导出也按它对齐
            "train_args": {  # 本次训练关键超参快照（resume 时 epochs 以断点为准）
                "epochs": epochs,
                "batch": batch,
                "device": device_name,
                "resume": bool(args.resume),
                # 调试台可用命令行覆盖部分超参：记录是否覆盖过，避免产物无法复现
                "cli_override": bool(args.epochs or args.batch or args.imgsz or args.device),
            },
            "classes": [{"id": c["id"], "name": c["name"]} for c in classes_cfg["classes"]],
            "classes_file": args.classes,
            "metrics_val": {  # 验证集整体指标（本轮 best.val 实测，4 位小数）
                "mAP50": round(float(metrics.box.map50), 4),
                "mAP50_95": round(float(metrics.box.map), 4),
            },
            "weights": {  # 相对版本目录的权重路径；last.pt 缺失时记 None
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
