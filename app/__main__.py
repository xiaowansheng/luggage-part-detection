"""命令行入口：``python -m app`` 与 PyInstaller 可执行文件共用。

启动方式与 uvicorn 等价（默认 127.0.0.1:8000，单 worker）::

    python -m app --host 127.0.0.1 --port 8000
    suitcase-api.exe --host 0.0.0.0 --port 8000

服务配置（后端、阈值、模型路径等）仍走 ``SUITCASE_*`` 环境变量 / ``.env``；
这里只暴露监听地址、端口与日志级别。批量任务状态存进程内存，固定单 worker
（不提供 --workers 扩容，多实例需先引入共享存储，见 README「部署要点」）。
"""
from __future__ import annotations

import argparse

# uvicorn 认可的日志级别（Settings.log_level 非法值按 info 兜底，与 _setup_logging 一致）
_UVICORN_LOG_LEVELS = ("critical", "error", "warning", "info", "debug", "trace")


def build_parser() -> argparse.ArgumentParser:
    """命令行参数：只保留服务启动需要的监听地址、端口与日志级别。"""
    parser = argparse.ArgumentParser(
        prog="suitcase-api",
        description="行李箱部件识别推理服务（FastAPI + uvicorn，单 worker）",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址，默认 127.0.0.1；确需局域网访问才用 0.0.0.0",
    )
    parser.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    parser.add_argument(
        "--log-level",
        default=None,
        help="日志级别（critical/error/warning/info/debug/trace）；默认取 SUITCASE_LOG_LEVEL",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数并启动单进程 uvicorn；应用实例由 app.main 按环境变量装配一次。"""
    args = build_parser().parse_args(argv)

    import uvicorn

    # 延迟导入：--help 不触发 Settings/检测器初始化（模型加载与预热在 import 时发生）
    from app.main import app

    settings = app.state.settings
    log_level = (args.log_level or settings.log_level).strip().lower()
    if log_level not in _UVICORN_LOG_LEVELS:
        log_level = "info"
    uvicorn.run(app, host=args.host, port=args.port, log_level=log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
