"""训练配置解析：预训练权重与模型规模的一致性（scripts/train.py）。"""
from __future__ import annotations

import pytest

from scripts.train import resolve_base_weights


class TestResolveBaseWeights:
    def test_variant_derives_weights(self):
        """base_weights 留空时由 variant 推导为 <variant>.pt。"""
        assert resolve_base_weights({}, {"variant": "yolo26s"}) == ("yolo26s.pt", "yolo26s")

    def test_scale_taken_from_root_weights(self):
        """根目录权重以文件名表示规模，variant 缺省时按文件名补齐。"""
        assert resolve_base_weights({"base_weights": "yolo26m.pt"}, {}) == (
            "yolo26m.pt",
            "yolo26m",
        )

    def test_custom_path_keeps_variant(self):
        """自定义路径（微调自家权重）保留显式 variant，不按 best 推断规模。"""
        base, variant = resolve_base_weights(
            {"base_weights": "models/v0/weights/best.pt"}, {"variant": "yolo26n"}
        )
        assert base == "models/v0/weights/best.pt"
        assert variant == "yolo26n"

    def test_custom_root_weight_keeps_variant(self):
        """根目录的自定义权重不按文件名推断规模（yolo26n-objv1-150 ≠ 官方规模名）。"""
        base, variant = resolve_base_weights(
            {"base_weights": "yolo26n-objv1-150.pt"}, {"variant": "yolo26n"}
        )
        assert base == "yolo26n-objv1-150.pt"
        assert variant == "yolo26n"

    def test_mismatch_exits(self):
        """variant 与根目录权重文件名不一致立即退出，避免 meta.json 记录错误规模。"""
        with pytest.raises(SystemExit) as exc:
            resolve_base_weights({"base_weights": "yolo26s.pt"}, {"variant": "yolo26n"})
        assert "不匹配" in str(exc.value)

    def test_missing_both_exits(self):
        """两项都缺省时无法确定预训练权重，直接退出。"""
        with pytest.raises(SystemExit):
            resolve_base_weights({}, {})

    def test_custom_path_without_variant_exits(self):
        """自定义权重缺少 variant 时无法记录规模，直接退出。"""
        with pytest.raises(SystemExit):
            resolve_base_weights({"base_weights": "models/v0/weights/best.pt"}, {})
