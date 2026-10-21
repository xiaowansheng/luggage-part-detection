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
    if head == "end-to-end":
        if dims[2] != 6:
            return f"端到端头输出最后一维应为 6，实际 {dims}"
        if isinstance(dims[1], int) and dims[1] > 300:
            return f"端到端头每图上限 300 个检测，实际 {dims[1]}"
        return None
    expected = 4 + num_classes
    if isinstance(dims[1], int) and dims[1] != expected:
        return f"one-to-many 头输出通道应为 4+nc={expected}，实际 {dims[1]}"
    return None


def main() -> None:
    args = parse_args()
    weights = Path(args.weights) if args.weights else find_weights()
    if weights is None or not Path(weights).exists() or weights.suffix != ".pt":
        sys.exit("未找到 .pt 权重，请用 --weights 指定 models/<版本>/weights/best.pt")

    train_cfg = load_yaml(resolve(args.config))
    meta = load_meta(weights)
    imgsz = args.imgsz or int(meta.get("imgsz") or train_cfg["model"].get("imgsz", 960))

    head = args.head or (train_cfg.get("export") or {}).get("head", "one-to-many")
    if head not in ("one-to-many", "end-to-end"):
        sys.exit(f"未知的导出头: {head}（可选 one-to-many / end-to-end）")

    from ultralytics import YOLO

    model = YOLO(str(weights))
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
    target = weights.parent / "model.onnx"
    if exported_path.resolve() != target.resolve():
        shutil.move(str(exported_path), target)

    # onnxruntime 自检：加载 + 跑一个 dummy batch + 校验输出布局
    import onnxruntime as ort

    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    batch = 1 if args.no_dynamic else 2
    dummy = np.zeros((batch, 3, imgsz, imgsz), dtype=np.float32)
    output = session.run(None, {input_name: dummy})[0]
    num_classes = len(meta.get("classes") or []) or len(
        dict(getattr(model, "names", {}) or {})
    )
    print(f"[自检] 输入 {input_name}: {dummy.shape} -> 输出: {output.shape} (head={head})")

    error = _check_output_layout(output.shape, head, num_classes)
    if error:
        sys.exit(f"[自检失败] {error}；请确认 --head 与实际导出图一致")

    save_meta(
        weights,
        {
            "onnx": {
                "path": "weights/model.onnx",
                "imgsz": imgsz,
                "head": head,
                "nms_free": head == "end-to-end",
                "dynamic_batch": not args.no_dynamic,
                "opset": args.opset or "ultralytics-default",
                "exported_at": datetime.now().isoformat(timespec="seconds"),
                "output_shape": list(output.shape),
            }
        },
    )
    print(f"[完成] ONNX 模型: {target}")
    print("        启动 ONNX 推理服务: SUITCASE_BACKEND=onnx uvicorn app.main:app")
    if head == "end-to-end":
        print("        注意：端到端头每图最多 300 个检测，且不再执行 NMS 后处理")


if __name__ == "__main__":
    main()
