# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置：行李箱部件识别服务（推理服务单目录可执行程序）。

构建（仓库根目录，先装依赖）：
    python -m pip install -r requirements-build.txt
    python -m PyInstaller --noconfirm --clean suitcase-api.spec

产物：dist/suitcase-api/（onedir 目录；Windows 入口为 suitcase-api.exe，
Linux/macOS 为同名可执行文件）。打包口径与 Dockerfile 一致：只含推理运行所需
（onnxruntime / mock 后端），显式排除 torch / ultralytics 训练栈；
app/static/debug.html 与 configs/classes.yaml 作为内置资源随包分发
（解包到 _internal/，由 app.config.resolve_path 回退读取），
models/、.env、data/ 运行期放在可执行文件同级目录。
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve()  # noqa: F821  # PyInstaller 注入：spec 所在目录（仓库根）

# 内置只读资源（解包到 sys._MEIPASS，onedir 即 <产物目录>/_internal）：
# - app/static/debug.html：/debug 调试页（无构建单文件）；
# - configs/classes.yaml：启动时加载的权威类别表（缺失会 fail fast）；
# - configs/train.yaml：调试台环境页展示训练配置快照（缺失时降级为空，非启动必需）。
datas = [
    (str(ROOT / "app" / "static"), "app/static"),
    (str(ROOT / "configs" / "classes.yaml"), "configs"),
    (str(ROOT / "configs" / "train.yaml"), "configs"),
]
# 调试台「环境信息」用 importlib.metadata 展示依赖版本：PyInstaller 默认不收集
# dist-info，这里显式带上，避免冻结后页面上的版本号全部显示缺失。
for _dist in (
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "numpy",
    "pillow",
    "pyyaml",
    "onnxruntime",
):
    datas += copy_metadata(_dist)

# uvicorn 的 loop / http / lifespan 实现在运行时按配置动态 import：
# pyinstaller-hooks-contrib 自带 hook-uvicorn 也会收集，这里显式列一份兜底。
# onnxruntime 的 capi 原生 DLL / pyd 由 hook-onnxruntime（collect_dynamic_libs）收集。
hiddenimports = collect_submodules("uvicorn")

# 训练/开发栈不进推理包（与 Docker 镜像同口径，避免开发机环境把产物撑到 GB 级）。
# 源码里 torch / ultralytics 都是函数内延迟导入且自带 try/except 兜底：
# 排除后 debug_env 环境页按「未安装」展示，运行时选择对应后端会得到清晰导入错误。
excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "cv2",
    "matplotlib",
    "scipy",
    "pandas",
    "onnx",
    "onnxslim",
    "pytest",
    "tkinter",
]

a = Analysis(
    [str(ROOT / "app" / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="suitcase-api",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # 不用 UPX：压缩 onnxruntime 等原生 DLL 收益有限，还容易触发杀软误报/加载失败
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="suitcase-api",
)
