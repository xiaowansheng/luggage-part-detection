"""导出入口：把 .pt 权重导出为 ONNX 并做推理自检（设计文档 8 部署方案：CPU + ONNX Runtime）。

用法（仓库根目录）：
    python scripts/export_model.py                                  # 默认最新 best.pt
    python scripts/export_model.py --weights models/suitcase-parts-v1/weights/best.pt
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
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--no-dynamic", action="store_true", help="关闭动态 batch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights) if args.weights else find_weights()
    if weights is None or not Path(weights).exists() or weights.suffix != ".pt":
        sys.exit("未找到 .pt 权重，请用 --weights 指定 models/<版本>/weights/best.pt")

    train_cfg = load_yaml(resolve(args.config))
    meta = load_meta(weights)
    imgsz = args.imgsz or int(meta.get("imgsz") or train_cfg["model"].get("imgsz", 960))

    from ultralytics import YOLO

    model = YOLO(str(weights))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=not args.no_dynamic,
        simplify=True,
        opset=args.opset,
    )
    exported_path = Path(exported)
    target = weights.parent / "model.onnx"
    if exported_path.resolve() != target.resolve():
        shutil.move(str(exported_path), target)

    # onnxruntime 自检：加载 + 跑一个 dummy batch
    import onnxruntime as ort

    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    batch = 1 if args.no_dynamic else 2
    dummy = np.zeros((batch, 3, imgsz, imgsz), dtype=np.float32)
    output = session.run(None, {input_name: dummy})[0]
    print(f"[自检] 输入 {input_name}: {dummy.shape} -> 输出: {output.shape}")

    save_meta(
        weights,
        {
            "onnx": {
                "path": "weights/model.onnx",
                "imgsz": imgsz,
                "dynamic_batch": not args.no_dynamic,
                "opset": args.opset,
                "exported_at": datetime.now().isoformat(timespec="seconds"),
                "output_shape": list(output.shape),
            }
        },
    )
    print(f"[完成] ONNX 模型: {target}")
    print("        启动 ONNX 推理服务: SUITCASE_BACKEND=onnx uvicorn app.main:app")


if __name__ == "__main__":
    main()
