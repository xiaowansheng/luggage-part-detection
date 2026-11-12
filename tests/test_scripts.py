"""scripts/ 公共工具与训练/评估脚本的单元测试（不依赖 ultralytics / 模型权重）。

覆盖：find_weights 默认权重发现（不被新导出的 ONNX 劫持）、批次分组划分与
「已划分后新增图片」告警、重训前旧产物清理、评估前类别口径校验、导出数值
比对的匹配逻辑。
"""
from __future__ import annotations

import json
import os
import time

import pytest

from scripts import common
from scripts import evaluate as evaluate_module
from scripts import train as train_module


# ---------------------------------------------------------------------------
# find_weights：默认权重发现
# ---------------------------------------------------------------------------


def _make_version(root, name: str, files: dict[str, bytes], age_seconds: float = 0.0):
    weights_dir = root / "models" / name / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        p = weights_dir / fname
        p.write_bytes(content)
        if age_seconds:
            old = time.time() - age_seconds
            os.utime(p, (old, old))
    return weights_dir


class TestFindWeights:
    def test_pt_wins_over_newer_onnx(self, tmp_path, monkeypatch):
        """导出后 ONNX 必然更新，但默认权重发现必须优先 best.pt（防劫持）。"""
        monkeypatch.setattr(common, "ROOT", tmp_path)
        w = _make_version(tmp_path, "v1", {"best.pt": b"pt", "model.onnx": b"onnx"},
                          age_seconds=0.0)
        # best.pt 设旧，model.onnx 保持新：旧逻辑会返回 onnx
        old = time.time() - 5000
        os.utime(w / "best.pt", (old, old))
        assert common.find_weights() == w / "best.pt"

    def test_falls_back_to_onnx_only_without_pt(self, tmp_path, monkeypatch):
        monkeypatch.setattr(common, "ROOT", tmp_path)
        w = _make_version(tmp_path, "v1", {"model.onnx": b"onnx"})
        assert common.find_weights() == w / "model.onnx"

    def test_newest_version_wins(self, tmp_path, monkeypatch):
        monkeypatch.setattr(common, "ROOT", tmp_path)
        w_old = _make_version(tmp_path, "v1", {"best.pt": b"old"}, age_seconds=5000)
        w_new = _make_version(tmp_path, "v2", {"best.pt": b"new"}, age_seconds=0.0)
        assert common.find_weights() == w_new / "best.pt"
        assert w_old.exists()  # 未被删除，仅排序

    def test_returns_none_when_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr(common, "ROOT", tmp_path)
        (tmp_path / "models").mkdir()
        assert common.find_weights() is None


# ---------------------------------------------------------------------------
# 批次分组划分
# ---------------------------------------------------------------------------


class TestBatchKey:
    def test_underscore_prefix(self):
        assert common._batch_key("batch01_img0001") == "batch01"

    def test_dash_prefix(self):
        assert common._batch_key("cam2-0007") == "cam2"

    def test_no_prefix(self):
        assert common._batch_key("plainname") == "plainname"


class TestSplitDataset:
    def _setup_flat(self, tmp_path, batches: dict[str, int]):
        images = tmp_path / "datasets" / "images"
        labels = tmp_path / "datasets" / "labels"
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for batch, n in batches.items():
            for i in range(n):
                stem = f"{batch}_{i:04d}"
                (images / f"{stem}.jpg").write_bytes(b"x")
                (labels / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        return images

    def test_same_batch_stays_in_same_split(self, tmp_path):
        """同批次图片必须整组进入同一 split（防相邻帧泄漏到测试集）。"""
        images = self._setup_flat(
            tmp_path, {"batch01": 2, "batch02": 2, "batch03": 2, "batch04": 2,
                       "batch05": 2, "batch06": 2, "batch07": 2, "batch08": 2,
                       "batch09": 2, "batch10": 2}
        )
        counts = common.split_dataset_if_needed({"root": str(tmp_path / "datasets")}, seed=42)
        total = sum(counts.values())
        assert total == 20
        assert counts["train"] > 0 and counts["val"] > 0
        for split in ("train", "val", "test"):
            names = {p.name for p in (images / split).glob("*.jpg")}
            for batch in (f"batch{i:02d}" for i in range(1, 11)):
                members = {n for n in names if n.startswith(batch)}
                assert len(members) in (0, 2), f"{batch} 被拆散到不同 split"

    def test_warns_on_new_unsplit_images(self, tmp_path, capsys):
        """已划分后新增到扁平目录的图片会被静默忽略——必须打印警告。"""
        images = tmp_path / "datasets" / "images"
        (images / "train").mkdir(parents=True)
        (images / "train" / "a.jpg").write_bytes(b"x")
        (images / "new1.jpg").write_bytes(b"y")
        (images / "new2.jpg").write_bytes(b"y")

        counts = common.split_dataset_if_needed({"root": str(tmp_path / "datasets")}, seed=42)
        assert counts == {"train": 1, "val": 0, "test": 0}
        out = capsys.readouterr().out
        assert "2 张未划分的新图片" in out
        assert "new1.jpg" in out

    def test_no_warning_when_flat_already_split(self, tmp_path, capsys):
        """扁平原文件与 split 内同名（拷贝式划分的常态）不告警。"""
        images = tmp_path / "datasets" / "images"
        (images / "train").mkdir(parents=True)
        (images / "train" / "a.jpg").write_bytes(b"x")
        (images / "a.jpg").write_bytes(b"x")  # 拷贝式划分留下的原文件
        common.split_dataset_if_needed({"root": str(tmp_path / "datasets")}, seed=42)
        assert "未划分的新图片" not in capsys.readouterr().out

    def test_random_split_requires_flag(self, tmp_path, capsys):
        """无批次前缀时默认退出，不允许静默随机划分。"""
        images = tmp_path / "datasets" / "images"
        images.mkdir(parents=True)
        for i in range(5):
            (images / f"img{i}.jpg").write_bytes(b"x")
        with pytest.raises(SystemExit) as exc:
            common.split_dataset_if_needed({"root": str(tmp_path / "datasets")}, seed=42)
        assert "批次" in str(exc.value)


# ---------------------------------------------------------------------------
# 重训前旧产物清理
# ---------------------------------------------------------------------------


class TestClearStaleArtifacts:
    def test_removes_old_onnx_meta_record_and_reports(self, tmp_path):
        out = tmp_path / "models" / "v1"
        weights = out / "weights"
        weights.mkdir(parents=True)
        (weights / "model.onnx").write_bytes(b"old onnx")
        (weights / "best.onnx").write_bytes(b"old fallback onnx")
        (weights / "best.pt").write_bytes(b"new pt")
        (out / "eval_test.md").write_text("old report")
        (out / "eval_test.json").write_text("{}")
        (out / "meta.json").write_text(
            json.dumps({"version": "v1", "imgsz": 1280, "onnx": {"head": "one-to-many"}}),
            encoding="utf-8",
        )

        train_module._clear_stale_artifacts(out)

        assert not (weights / "model.onnx").exists()
        assert not (weights / "best.onnx").exists()  # 兼容发现名也要清理
        assert (weights / "best.pt").exists()  # 权重本身不动
        assert not (out / "eval_test.md").exists()
        assert not (out / "eval_test.json").exists()
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        assert "onnx" not in meta
        assert meta["version"] == "v1" and meta["imgsz"] == 1280  # 其余记录保留

    def test_noop_on_fresh_dir(self, tmp_path, capsys):
        out = tmp_path / "models" / "fresh"
        out.mkdir(parents=True)
        train_module._clear_stale_artifacts(out)
        assert "清理" not in capsys.readouterr().out

    def test_survives_locked_onnx(self, tmp_path, capsys, monkeypatch):
        """旧 ONNX 删除失败（如被服务占用）只警告，不抛异常。"""
        import pathlib

        out = tmp_path / "models" / "v1"
        weights = out / "weights"
        weights.mkdir(parents=True)
        onnx_file = weights / "model.onnx"
        onnx_file.write_bytes(b"old")
        (out / "meta.json").write_text(json.dumps({"onnx": {"head": "x"}}), encoding="utf-8")

        original_unlink = pathlib.Path.unlink

        def locked_unlink(self, *args, **kwargs):
            if self == onnx_file:
                raise OSError("file in use")
            return original_unlink(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "unlink", locked_unlink)
        train_module._clear_stale_artifacts(out)
        assert "无法删除" in capsys.readouterr().out
        assert "onnx" not in json.loads((out / "meta.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 评估前类别口径校验
# ---------------------------------------------------------------------------


class TestValidateClassNames:
    def test_match_passes(self):
        evaluate_module.validate_class_names(
            {0: "suitcase_body", 1: "telescopic_handle"},
            {0: "suitcase_body", 1: "telescopic_handle"},
            "best.pt",
        )

    def test_mismatch_exits(self):
        with pytest.raises(SystemExit) as exc:
            evaluate_module.validate_class_names(
                {0: "suitcase_body", 1: "wheel"},
                {0: "suitcase_body", 1: "suitcase_wheel"},
                "best.pt",
            )
        assert "不一致" in str(exc.value)

    def test_count_mismatch_exits(self):
        with pytest.raises(SystemExit):
            evaluate_module.validate_class_names(
                {0: "a", 1: "b"}, {0: "a", 1: "b", 2: "c"}, "best.pt"
            )

    def test_empty_names_warns_only(self, capsys):
        evaluate_module.validate_class_names({}, {0: "a"}, "model.onnx")
        assert "无法校验" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 导出数值比对：匹配逻辑（不含需要 ultralytics 的完整链路）
# ---------------------------------------------------------------------------


class TestMatchBoxes:
    def test_matched_when_same_class_and_iou(self):
        from scripts.export_model import _match_boxes

        ref = [(0, 0.9, (0, 0, 10, 10))]
        assert _match_boxes(ref, [(0, 0.88, (0, 0, 10, 10))], 0.85) == []

    def test_unmatched_when_displaced(self):
        from scripts.export_model import _match_boxes

        ref = [(0, 0.9, (0, 0, 10, 10))]
        cand = [(0, 0.9, (50, 50, 60, 60))]
        assert _match_boxes(ref, cand, 0.85) == cand

    def test_unmatched_when_class_differs(self):
        from scripts.export_model import _match_boxes

        ref = [(0, 0.9, (0, 0, 10, 10))]
        cand = [(1, 0.9, (0, 0, 10, 10))]
        assert _match_boxes(ref, cand, 0.85) == cand

    def test_empty_candidates(self):
        from scripts.export_model import _match_boxes

        assert _match_boxes([(0, 0.9, (0, 0, 10, 10))], [], 0.85) == []
