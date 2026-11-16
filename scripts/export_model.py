"""导出入口：把 .pt 权重导出为 ONNX 并做推理自检（设计文档 8 部署方案：CPU + ONNX Runtime）。

用法（仓库根目录）：
    python scripts/export_model.py                                  # 默认最新 best.pt
    python scripts/export_model.py --weights models/suitcase-parts-v1/weights/best.pt
    python scripts/export_model.py --head end-to-end                # 导出无 NMS 端到端头

导出头（--head）仅对 YOLO26 等双头模型生效：one-to-many 输出 (N, 4+nc, 8400) 需 NMS，
end-to-end 输出 (N, 300, 6) 原生无 NMS。两个头训练时都会训练，切换不需重训。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import find_weights, load_meta, load_yaml, resolve, save_meta  # noqa: E402


def parse_args() -> argparse.Namespace:
    """解析导出命令行参数；0/空串表示用 meta 或 configs/train.yaml 的缺省值。

    --head 仅对 YOLO26 等双头模型有意义（one-to-many 需 NMS / end-to-end 无 NMS）；
    --no-dynamic 关闭动态 batch 维；--opset 传 0 表示由 ultralytics 自行选择。
    """
    parser = argparse.ArgumentParser(description="导出 ONNX 模型")
    parser.add_argument("--weights", default="", help="best.pt 路径；缺省自动发现最新版本")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--imgsz", type=int, default=0, help="导出分辨率；缺省取 meta/config")
    parser.add_argument(
        "--head",
        choices=["one-to-many", "end-to-end"],
        default="",
        help="导出头（YOLO26 双头模型专用）；缺省取 configs/train.yaml 的 export.head",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=0,
        help="ONNX opset；0 = 由 ultralytics 自行选择（推荐，跨版本更稳）",
    )
    parser.add_argument("--no-dynamic", action="store_true", help="关闭动态 batch")
    return parser.parse_args()


def _check_output_layout(output_shape, head: str, num_classes: int) -> str | None:
    """按导出头校验 ONNX 输出形状，返回错误说明（None = 通过）。

    one-to-many: (N, 4+nc, 8400) / end-to-end: (N, 300, 6)
    """
    dims = list(output_shape)
    if len(dims) != 3:
        return f"输出维度 {dims} 不符合预期（应为 3 维）"
    # 动态 batch 导出时部分维可能是符号串而非 int，只校验能确定的静态维
    if head == "end-to-end":
        if dims[2] != 6:
            return f"端到端头输出最后一维应为 6，实际 {dims}"
        if isinstance(dims[1], int) and dims[1] > 300:
            return f"端到端头每图上限 300 个检测，实际 {dims[1]}"
        return None
    expected = 4 + num_classes  # one-to-many 输出通道：4 个框坐标分量 + nc 个类别分数
    if isinstance(dims[1], int) and dims[1] != expected:
        return f"one-to-many 头输出通道应为 4+nc={expected}，实际 {dims[1]}"
    return None


def _iou(a: tuple, b: tuple) -> float:
    """计算两个 (x1, y1, x2, y2) 框的交并比；不相交或退化成空框时返回 0.0。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    if inter <= 0:
        return 0.0
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    return inter / (area_a + area_b - inter) if area_a + area_b > inter else 0.0


def _match_boxes(
    reference: list[tuple[int, float, tuple]],
    candidates: list[tuple[int, float, tuple]],
    min_iou: float,
) -> list[tuple[int, float, tuple]]:
    """返回 candidates 中找不到同类别、IoU≥min_iou 参考框的多余检测。"""
    unmatched = []
    for c in candidates:
        if not any(c[0] == r[0] and _iou(c[2], r[2]) >= min_iou for r in reference):
            unmatched.append(c)
    return unmatched


def _numeric_consistency_check(
    weights: Path, onnx_path: Path, imgsz: int, head: str, conf: float = 0.05
) -> None:
    """同一张固定随机图分别过 .pt 与导出的 ONNX，比对检测框是否一致。

    输出形状对不上时 _check_output_layout 已经能拦，这里管「形状对但数值漂了」
    （opset / simplify 引入的劣化）。比对基础设施本身不可用时只告警跳过，
    不阻断导出；one-to-many 头出现明确的不一致才失败（端到端头与 .pt 预测
    走不同后处理，只做单向告警统计）。
    """
    from PIL import Image

    from app.config import Settings
    from app.services.detector import OnnxDetector
    from app.utils.classes import ClassCatalog, ClassMeta

    try:
        from ultralytics import YOLO

        pt_model = YOLO(str(weights))
        names = dict(pt_model.names or {})
        if not names:
            print("[自检] 权重未携带类别名，跳过数值一致性比对")
            return

        # 固定种子的随机噪声图：比对可复现，且不依赖某张真实样本的偶然性
        rng = np.random.default_rng(20261111)
        pil = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))

        # .pt 侧：与导出同分辨率、CPU 上确定性推理
        pt_res = pt_model.predict(
            pil, imgsz=imgsz, conf=conf, iou=0.7, device="cpu", verbose=False
        )[0]
        # .pt 侧结果规整成 (类别 id, 置信度, xyxy 坐标)；两侧各截前 100 框，防极端输出拖垮比对
        pt_boxes = [
            (int(b.cls.item()), float(b.conf.item()), tuple(float(v) for v in b.xyxy[0].tolist()))
            for b in pt_res.boxes
        ][:100]

        # ONNX 侧：用服务端同一条解码链路（letterbox/阈值/NMS/坐标还原）
        catalog = ClassCatalog(
            version="export-check",
            classes=[
                ClassMeta(
                    id=int(i), name=str(n), cn_name=str(n), group="",
                    color=(255, 255, 255), first_batch=True,
                )
                for i, n in sorted(names.items())
            ],
        )
        detector = OnnxDetector(
            onnx_path, catalog, Settings(backend="onnx", conf_threshold=conf, iou_threshold=0.7)
        )
        onnx_dets, _ = detector.detect(pil)
        onnx_boxes = [
            (d.class_id, d.confidence, d.bbox) for d in onnx_dets
        ][:100]

        if not pt_boxes and not onnx_boxes:
            print("[自检] 两侧均未检出目标，数值一致性比对为空通过（换真实样本可复核）")
            return

        if head == "one-to-many":
            # 双向各匹配一遍：任一方向出现「同类别 IoU≥0.85 都配不上」的框即判定不一致
            miss_a = _match_boxes(pt_boxes, onnx_boxes, 0.85)
            miss_b = _match_boxes(onnx_boxes, pt_boxes, 0.85)
            if miss_a or miss_b:
                sys.exit(
                    "[自检失败] .pt 与 ONNX 检测框不一致（同图同阈值），导出可能引入数值劣化:\n"
                    f"  仅 .pt 检出: {miss_a[:3]}\n  仅 ONNX 检出: {miss_b[:3]}"
                )
            print(f"[自检] 数值一致：pt {len(pt_boxes)} 框 / onnx {len(onnx_boxes)} 框全部匹配")
        else:  # end-to-end：one-to-one 头与 .pt 的 NMS 后处理不同，只做单向告警
            miss = _match_boxes(pt_boxes, onnx_boxes, 0.80)
            if miss:
                print(
                    f"[警告] 端到端头有 {len(miss)} 个框在 .pt 预测中无匹配"
                    f"（one-to-one 与 NMS 后处理存在合理差异，供参考）: {miss[:3]}"
                )
            else:
                print(f"[自检] 数值一致：pt {len(pt_boxes)} 框在 ONNX 端均匹配")
    except SystemExit:
        raise
    except Exception as exc:
        # 比对基础设施不可用（缺依赖/环境问题）不应阻断导出
        print(f"[警告] 数值一致性比对未能执行（不影响导出）: {exc}")


def main() -> None:
    """导出 ONNX，自检全部通过后才覆盖 weights/model.onnx 并更新 meta.json。

    流程：权重发现 -> meta 类别表核对 -> 导出候选文件 -> ORT 形状自检 ->
    数值一致性比对 -> 移动为 model.onnx -> meta.json 记录 onnx 段。
    自检失败即退出，不覆盖线上模型（服务端 auto 后端按 model.onnx 加载）。
    """
    args = parse_args()
    # 缺省自动发现最新 best.pt；只认 .pt（拿 ONNX 再导出没有意义）
    weights = Path(args.weights) if args.weights else find_weights()
    if weights is None or not Path(weights).exists() or weights.suffix != ".pt":
        sys.exit("未找到 .pt 权重，请用 --weights 指定 models/<版本>/weights/best.pt")

    train_cfg = load_yaml(resolve(args.config))
    # meta.json 是训练期写入的溯源记录（imgsz/classes/版本），导出前先读取核对
    meta = load_meta(weights)
    # 兜底默认与 train.py 的 model.imgsz 保持一致（1280），避免 meta/配置同时缺失时导出分辨率悄悄偏移
    imgsz = args.imgsz or int(meta.get("imgsz") or train_cfg["model"].get("imgsz", 1280))

    # 导出头优先级：命令行 --head > configs/train.yaml 的 export.head > one-to-many
    head = args.head or (train_cfg.get("export") or {}).get("head", "one-to-many")
    if head not in ("one-to-many", "end-to-end"):
        sys.exit(f"未知的导出头: {head}（可选 one-to-many / end-to-end）")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    # meta.json 的类别表是 ONNX 服务的通道映射依据；与权重自带类别名不一致时
    # 必须先拦下，否则导出的 ONNX 会按错误类别表解码（数值自检也可能因类别
    # 不同而报成「数值不一致」，掩盖真实原因）
    pt_names = [
        str(name) for _, name in sorted(dict(getattr(model, "names", {}) or {}).items())
    ]
    meta_classes = meta.get("classes") or []
    # 容错提取：meta 缺失或格式异常时记空列表，跳过比对而不是崩溃
    meta_names = (
        [str(c.get("name") or "") for c in meta_classes if isinstance(c, dict)]
        if isinstance(meta_classes, list)
        else []
    )
    if meta_names and pt_names and meta_names != pt_names:
        sys.exit(
            "meta.json 类别表与权重携带的类别名不一致，导出的 ONNX 会按错误类别表解码:\n"
            f"  meta: {meta_names}\n  权重: {pt_names}\n"
            "请确认没有把不同实验的 best.pt / meta.json 混放。"
        )

    # 导出参数：dynamic 开动态 batch（--no-dynamic 关闭）；simplify 精简计算图；
    # opset 未指定时由 ultralytics 选择（跨版本兼容性更稳）
    export_kwargs: dict = {
        "format": "onnx",
        "imgsz": imgsz,
        "dynamic": not args.no_dynamic,
        "simplify": True,
    }
    if args.opset > 0:
        export_kwargs["opset"] = args.opset
    if head == "end-to-end":
        # YOLO26 双头：nms=False 选中 one-to-one 头，导出无 NMS 的端到端图
        export_kwargs["nms"] = False

    # YOLOv8 等单头模型没有 nms 开关，传了会报错——这里翻译成可操作提示
    try:
        exported = model.export(**export_kwargs)
    except Exception as exc:  # noqa: BLE001 - 需要把三方库异常翻译成可操作提示
        if head == "end-to-end" and "nms" in str(exc).lower():
            sys.exit(
                f"导出端到端头失败: {exc}\n"
                "该开关仅适用于双头模型（如 YOLO26）；若权重为 YOLOv8 等单头模型，"
                "请改回 --head one-to-many。"
            )
        raise
    exported_path = Path(exported)
    # 服务端约定的加载位置：与 best.pt 同目录的 model.onnx（meta 记 weights/model.onnx）
    target = weights.parent / "model.onnx"

    # 自检针对刚导出的候选文件；全部通过后才覆盖线上 model.onnx，
    # 避免自检失败时把上一轮可用模型提前替换掉
    import onnxruntime as ort

    # 用 CPU provider 自检：与服务端 CPU 部署环境一致，且不依赖本机有无 GPU
    session = ort.InferenceSession(
        str(exported_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    # 动态 batch 导出用 2 验证 batch 维可变；静态导出只能喂 1
    batch = 1 if args.no_dynamic else 2
    # 全零输入足够做形状自检；数值层面另有 _numeric_consistency_check
    dummy = np.zeros((batch, 3, imgsz, imgsz), dtype=np.float32)
    # 取第一个输出（检测头主输出）做形状校验
    output = session.run(None, {input_name: dummy})[0]
    # 释放 ORT 对候选文件的句柄：Windows 下会话未关闭时 move 会报文件占用
    del session
    # 类别数优先取 meta.json（服务端通道映射基准），缺失时回退权重自带类别名
    num_classes = len(meta.get("classes") or []) or len(
        dict(getattr(model, "names", {}) or {})
    )
    print(f"[自检] 输入 {input_name}: {dummy.shape} -> 输出: {output.shape} (head={head})")

    error = _check_output_layout(output.shape, head, num_classes)
    if error:
        sys.exit(f"[自检失败] {error}；请确认 --head 与实际导出图一致")

    # 数值一致性：同图过 .pt 与 ONNX，比对检测框（比对不可用时只告警）
    _numeric_consistency_check(Path(weights), exported_path, imgsz, head)

    # ultralytics 通常已导出到权重同目录；仅当路径不同才需要移动到位
    if exported_path.resolve() != target.resolve():
        shutil.move(str(exported_path), target)

    save_meta(
        weights,
        {
            "onnx": {  # 服务端加载 ONNX 时读取的部署元信息
                "path": "weights/model.onnx",  # 相对版本目录
                "imgsz": imgsz,  # 导出分辨率（像素）
                "head": head,  # one-to-many / end-to-end：服务端据此选后处理
                "nms_free": head == "end-to-end",  # True = 端到端输出无需 NMS 后处理
                "dynamic_batch": not args.no_dynamic,  # batch 维是否可变
                "opset": args.opset or "ultralytics-default",  # 0 = 未指定，记占位串
                "exported_at": datetime.now().isoformat(timespec="seconds"),
                "output_shape": list(output.shape),  # 实测输出形状，部署侧核对用
            }
        },
    )
    print(f"[完成] ONNX 模型: {target}")
    print("        启动 ONNX 推理服务: SUITCASE_BACKEND=onnx uvicorn app.main:app")
    if head == "end-to-end":
        print("        注意：端到端头每图最多 300 个检测，且不再执行 NMS 后处理")


if __name__ == "__main__":
    main()
