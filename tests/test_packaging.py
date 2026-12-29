"""PyInstaller 打包配置与冻结运行路径（suitcase-api.spec / app/__main__.py / app.config）。"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from app import __main__ as entry
from app import config, errors
from app.schemas.debug import DebugTaskRequest
from app.services import debug_jobs

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "suitcase-api.spec"


class _FakeAnalysis:
    """Analysis 替身：只记录构造入参并提供 PYZ/EXE/COLLECT 需要的最小属性。"""

    def __init__(self, scripts, **kwargs):
        self.scripts = []  # EXE 侧读取的脚本 TOC 占位
        self.scripts_arg = scripts
        self.pure = []
        self.binaries = []
        self.datas = kwargs["datas"]


def _load_spec(monkeypatch) -> dict:
    """在未安装 PyInstaller 的测试环境执行 spec，捕获 Analysis/EXE/COLLECT 入参。"""
    # 注入 PyInstaller.utils.hooks 替身，避免测试依赖打包期依赖（requirements-dev 不含）
    hooks = types.ModuleType("PyInstaller.utils.hooks")
    hooks.collect_submodules = lambda name: [f"{name}.submodule"]
    hooks.copy_metadata = lambda name: [(f"{name}.dist-info", f"{name}.dist-info")]
    pkg = types.ModuleType("PyInstaller")
    utils = types.ModuleType("PyInstaller.utils")
    pkg.utils = utils
    utils.hooks = hooks
    for mod_name, mod in (
        ("PyInstaller", pkg),
        ("PyInstaller.utils", utils),
        ("PyInstaller.utils.hooks", hooks),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    captured: dict = {}

    def fake_analysis(scripts, **kwargs):
        captured["scripts"] = scripts
        captured["analysis_kwargs"] = kwargs
        return _FakeAnalysis(scripts, **kwargs)

    def fake_exe(*args, **kwargs):
        captured["exe_kwargs"] = kwargs
        return object()

    def fake_collect(*args, **kwargs):
        captured["collect_kwargs"] = kwargs
        return object()

    namespace = {
        "__name__": "suitcase_spec_under_test",
        "__file__": str(SPEC_PATH),
        "SPECPATH": str(REPO_ROOT),
        "Analysis": fake_analysis,
        "PYZ": lambda *args, **kwargs: object(),
        "EXE": fake_exe,
        "COLLECT": fake_collect,
    }
    exec(
        compile(SPEC_PATH.read_text(encoding="utf-8"), str(SPEC_PATH), "exec"),
        namespace,
    )
    return captured


class TestSpec:
    def test_entry_and_bundled_data_exist(self, monkeypatch):
        captured = _load_spec(monkeypatch)
        assert captured["scripts"] == [str(REPO_ROOT / "app" / "__main__.py")]
        datas = captured["analysis_kwargs"]["datas"]
        sources = {src for src, _dest in datas}
        assert str(REPO_ROOT / "app" / "static") in sources
        assert str(REPO_ROOT / "configs" / "classes.yaml") in sources
        assert str(REPO_ROOT / "configs" / "train.yaml") in sources
        # 仓库内引用的源路径必须真实存在，避免目录调整后 spec 悄悄失效
        # （dist-info 来自 copy_metadata，测试替身返回的是占位路径）
        for src, _dest in datas:
            if src.startswith(str(REPO_ROOT)):
                assert Path(src).exists(), src
        # 内置资源放 _internal 根下对应目录（app/static、configs），与 resolve_path 约定一致
        targets = {src: dest for src, dest in datas}
        assert targets[str(REPO_ROOT / "app" / "static")] == "app/static"
        assert targets[str(REPO_ROOT / "configs" / "classes.yaml")] == "configs"

    def test_training_stack_excluded_and_uvicorn_collected(self, monkeypatch):
        captured = _load_spec(monkeypatch)
        kwargs = captured["analysis_kwargs"]
        assert {"torch", "ultralytics"} <= set(kwargs["excludes"])
        assert "uvicorn.submodule" in kwargs["hiddenimports"]
        assert kwargs["pathex"] == [str(REPO_ROOT)]
        assert "fastapi.dist-info" in {dest for _src, dest in kwargs["datas"]}

    def test_onedir_console_exe(self, monkeypatch):
        captured = _load_spec(monkeypatch)
        assert captured["exe_kwargs"]["exclude_binaries"] is True
        assert captured["exe_kwargs"]["console"] is True
        assert captured["exe_kwargs"]["name"] == "suitcase-api"
        assert captured["collect_kwargs"]["name"] == "suitcase-api"


class TestFrozenResolvePath:
    """冻结后 ROOT=exe 目录、BUNDLE_ROOT=_internal：三类相对路径的回退顺序。"""

    @pytest.fixture
    def frozen_dirs(self, tmp_path, monkeypatch):
        deploy = tmp_path / "deploy"
        bundle = deploy / "_internal"
        cwd = tmp_path / "cwd"
        for d in (deploy, bundle, cwd):
            d.mkdir(parents=True)
        monkeypatch.setattr(config, "ROOT", deploy)
        monkeypatch.setattr(config, "BUNDLE_ROOT", bundle)
        monkeypatch.chdir(cwd)
        return deploy, bundle, cwd

    def test_cwd_existing_wins(self, frozen_dirs):
        deploy, _bundle, cwd = frozen_dirs
        (cwd / "models").mkdir()
        (deploy / "models").mkdir()
        assert config.resolve_path("models") == cwd / "models"

    def test_runtime_dir_falls_back_to_deploy_root(self, frozen_dirs):
        deploy, bundle, _cwd = frozen_dirs
        # 输出目录尚不存在时也必须落部署根（可读写、可持久化），不能落 _internal
        assert config.resolve_path("data/batch_jobs") == deploy / "data" / "batch_jobs"
        (deploy / "models").mkdir()
        assert config.resolve_path("models") == deploy / "models"
        assert bundle not in config.resolve_path("models").parents

    def test_bundled_resource_read_from_meipass_with_root_override(self, frozen_dirs):
        deploy, bundle, _cwd = frozen_dirs
        bundled = bundle / "configs" / "classes.yaml"
        bundled.parent.mkdir(parents=True)
        bundled.write_text("classes: []\n", encoding="utf-8")
        assert config.resolve_path("configs/classes.yaml") == bundled
        # exe 同级 configs 覆盖优先于内置资源
        override = deploy / "configs" / "classes.yaml"
        override.parent.mkdir(parents=True)
        override.write_text("classes: []\n", encoding="utf-8")
        assert config.resolve_path("configs/classes.yaml") == override

    def test_relative_to_root_tolerates_outside_path(self, tmp_path, monkeypatch):
        deploy = tmp_path / "deploy"
        deploy.mkdir()
        monkeypatch.setattr(config, "ROOT", deploy)
        inside = deploy / "models" / "v1" / "weights" / "model.onnx"
        inside.parent.mkdir(parents=True)
        inside.write_bytes(b"")
        outside = tmp_path / "elsewhere" / "model.onnx"
        outside.parent.mkdir()
        outside.write_bytes(b"")
        assert config.relative_to_root(inside) == "models/v1/weights/model.onnx"
        assert config.relative_to_root(outside) == str(outside)


class TestEntry:
    def test_defaults(self):
        args = entry.build_parser().parse_args([])
        assert args.host == "127.0.0.1"
        assert args.port == 8000
        assert args.log_level is None

    def test_main_runs_uvicorn_with_cli_overrides(self, monkeypatch):
        calls: dict = {}

        def fake_run(app, **kwargs):
            calls["app"] = app
            calls["kwargs"] = kwargs

        monkeypatch.setattr("uvicorn.run", fake_run)
        rc = entry.main(["--host", "0.0.0.0", "--port", "9000", "--log-level", "DEBUG"])
        assert rc == 0
        assert calls["app"].__class__.__name__ == "FastAPI"
        assert calls["kwargs"]["host"] == "0.0.0.0"
        assert calls["kwargs"]["port"] == 9000
        assert calls["kwargs"]["log_level"] == "debug"

    def test_invalid_configured_log_level_falls_back_to_info(self, monkeypatch):
        calls: dict = {}

        def fake_run(app, **kwargs):
            calls["kwargs"] = kwargs

        monkeypatch.setattr("uvicorn.run", fake_run)
        from app.main import app

        monkeypatch.setattr(app.state.settings, "log_level", "NOT-A-LEVEL")
        assert entry.main([]) == 0
        assert calls["kwargs"]["log_level"] == "info"


class TestFrozenDebugJobs:
    def test_script_tasks_rejected_in_packaged_build(self, monkeypatch):
        monkeypatch.setattr(debug_jobs, "FROZEN", True)
        with pytest.raises(errors.ApiError) as exc:
            debug_jobs.build_command(DebugTaskRequest(kind="train"))
        assert exc.value.status_code == 400
        assert "打包版" in exc.value.message
