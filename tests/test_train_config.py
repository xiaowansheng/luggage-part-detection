"""训练配置解析：预训练权重一致性、训练参数透传与校验（scripts/train.py）。"""
from __future__ import annotations

import pytest

from scripts import train as train_module
from scripts.train import collect_train_kwargs, resolve_base_weights, resolve_load_weights


class TestResolveBaseWeights:
    """预训练权重与 variant 的一致性解析：自动推导、显式路径保留 variant、不一致即退出。"""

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


class TestResolveLoadWeights:
    """续训必须加载本实验的 last.pt：退回预训练权重会让 ultralytics 按 COCO 权重的
    project/name 另建目录，并在 resume_training 里因 epoch=-1 断言失败。"""

    def test_not_resume_uses_base(self, tmp_path):
        """从头训练仍加载配置里的预训练权重。"""
        assert resolve_load_weights("yolo26m.pt", tmp_path, False) == "yolo26m.pt"

    def test_resume_uses_last_pt(self, tmp_path):
        """续训改用 <实验目录>/weights/last.pt。"""
        last = tmp_path / "weights" / "last.pt"
        last.parent.mkdir(parents=True)
        last.write_bytes(b"")
        assert resolve_load_weights("yolo26m.pt", tmp_path, True) == str(last)

    def test_resume_without_last_exits(self, tmp_path):
        """断点不存在时直接退出，不能静默退回预训练权重重新开始。"""
        with pytest.raises(SystemExit) as exc:
            resolve_load_weights("yolo26m.pt", tmp_path, True)
        assert "last.pt" in str(exc.value)


class TestResumeArgGuard:
    """参数组合的拒绝规则：不生效的组合必须报错，不能静默忽略。"""

    def test_resume_with_epochs_exits(self, monkeypatch):
        """--resume 与 --epochs 互斥：续训的轮次来自断点，传了也不会生效。"""
        monkeypatch.setattr("sys.argv", ["train.py", "--resume", "--epochs", "5"])
        with pytest.raises(SystemExit) as exc:
            train_module.main()
        assert "--epochs" in str(exc.value)


@pytest.fixture
def fake_legal_keys(monkeypatch):
    """固定合法键集合，避免测试依赖 ultralytics 是否安装。"""
    keys = {"epochs", "batch", "patience", "device", "cache", "lr0", "mosaic", "weight_decay"}
    monkeypatch.setattr(train_module, "_legal_train_keys", lambda: keys)
    return keys


class TestCollectTrainKwargs:
    """train / augmentation 两段合并为 model.train() 的 kwargs。"""

    def test_empty_sections(self, fake_legal_keys):
        """两段都空时不传任何额外参数，走 ultralytics 默认值。"""
        assert collect_train_kwargs({}, None) == {}

    def test_augmentation_overrides_train(self, fake_legal_keys):
        """同名键以 augmentation 为准（分组更具体）。"""
        out = collect_train_kwargs({"epochs": 50, "mosaic": 0.5}, {"mosaic": 1.0})
        assert out["epochs"] == 50
        assert out["mosaic"] == 1.0

    def test_device_auto_becomes_none(self, fake_legal_keys):
        """auto / 空串规整为 None，交给 ultralytics 自动选设备。"""
        assert collect_train_kwargs({"device": "auto"}, {})["device"] is None
        assert collect_train_kwargs({"device": ""}, {})["device"] is None

    def test_device_values_pass_through(self, fake_legal_keys):
        """显式设备原样透传（含 GPU 序号 0，不能被当成空值）。"""
        assert collect_train_kwargs({"device": "cuda:0"}, {})["device"] == "cuda:0"
        assert collect_train_kwargs({"device": 0}, {})["device"] == 0

    def test_none_values_dropped(self, fake_legal_keys):
        """yaml 里留空的参数不传给 ultralytics（None 会被当成显式取值）。"""
        out = collect_train_kwargs({"epochs": 10, "mosaic": None}, {})
        assert "mosaic" not in out
        assert out["epochs"] == 10

    def test_none_value_still_validated(self, fake_legal_keys):
        """空值不能绕过键名校验：拼错的键即使留空也要报错。"""
        with pytest.raises(SystemExit) as exc:
            collect_train_kwargs({"mosaik": None}, {})
        assert "mosaik" in str(exc.value)

    def test_unknown_key_exits(self, fake_legal_keys):
        """拼错的参数名直接退出，避免「配了却没生效」。"""
        with pytest.raises(SystemExit) as exc:
            collect_train_kwargs({"weight_deacy": 0.0005}, {})
        assert "未知的训练参数" in str(exc.value)
        assert "weight_deacy" in str(exc.value)

    def test_reserved_key_exits(self, fake_legal_keys, monkeypatch):
        """由脚本接管的键被拒绝，防止绕过产物目录与数据集一致性约束。"""
        monkeypatch.setattr(
            train_module, "_legal_train_keys", lambda: {"epochs", "data", "project", "name"}
        )
        with pytest.raises(SystemExit) as exc:
            collect_train_kwargs({"data": "datasets/other.yaml"}, {})
        assert "由脚本接管" in str(exc.value)

    def test_skips_validation_without_ultralytics(self, monkeypatch):
        """ultralytics 不可用时跳过参数名校验，不阻断其余流程。"""
        monkeypatch.setattr(train_module, "_legal_train_keys", lambda: None)
        assert collect_train_kwargs({"anything": 1}, {}) == {"anything": 1}


class TestRepoConfigs:
    """仓库内所有训练配置都要能通过参数名校验（防止改配置时写出无效参数）。"""

    # 无 ultralytics 环境下用来兜底的键名快照：抓常见拼写错误。
    # 装了 ultralytics 的环境会改用真实键集做完整校验；快照落后时
    # （新增的合法参数不在快照里）报错信息会提示以真实环境为准。
    _KEYS_SNAPSHOT = {
        "epochs", "batch", "patience", "save_period", "seed", "deterministic",
        "device", "workers", "cache", "amp", "optimizer", "lr0", "lrf",
        "momentum", "weight_decay", "cos_lr", "warmup_epochs",
        "warmup_momentum", "warmup_bias_lr", "box", "cls", "dfl", "val",
        "plots", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
        "scale", "shear", "perspective", "flipud", "fliplr", "bgr",
        "mosaic", "mixup", "copy_paste", "erasing", "auto_augment",
        "close_mosaic", "rect", "fraction", "overlap_mask", "mask_ratio",
        "multi_scale", "single_cls",
    }

    def test_all_train_configs_valid(self, monkeypatch):
        """遍历 configs/*.yaml 训练配置逐个过键名校验，防止改配置时写出 ultralytics 不认识的参数。"""
        from pathlib import Path

        import yaml

        root = Path(__file__).resolve().parents[1]
        configs = sorted((root / "configs").glob("*.yaml"))
        assert configs, "configs/ 下没有 yaml 配置"

        # 权威键集优先；没有 ultralytics 时用快照兜底，避免校验整体空转绿
        legal = train_module._legal_train_keys()
        if legal is None:
            legal = set(self._KEYS_SNAPSHOT)
        monkeypatch.setattr(train_module, "_legal_train_keys", lambda: legal)

        checked = []
        for path in configs:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            # classes.yaml 这类非训练配置没有 train / experiment 段，跳过
            if "train" not in cfg or "experiment" not in cfg:
                continue
            collect_train_kwargs(dict(cfg["train"]), cfg.get("augmentation"))
            checked.append(path.name)

        assert "train.yaml" in checked, f"未校验到基线配置，实际: {checked}"
        assert "train-focused.yaml" in checked and "train-yolo26m.yaml" in checked
