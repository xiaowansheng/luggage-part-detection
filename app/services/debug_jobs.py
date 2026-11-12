"""调试台脚本任务：以子进程运行 scripts/train.py / evaluate.py / export_model.py。

把训练、评估、导出搬到页面上，关键是「能看到日志、能停得掉、能被限制」：

- **只接受白名单脚本与结构化参数**：前端传 kind + 数值/枚举，argv 由服务端拼接，
  不存在把用户输入当命令执行的通路；
- **并发上限**（``debug_max_running_jobs``，默认 1）：训练会吃满 GPU/CPU，同时跑两个
  任务还会争抢 ``models/<版本>`` 同一个输出目录；
- **结束整棵进程树**：Windows 用 ``CREATE_NEW_PROCESS_GROUP`` + ``taskkill /T``，
  POSIX 用 ``start_new_session`` + ``killpg``——只 terminate 父进程会留下 dataloader
  worker 变孤儿进程继续占显存；
- **日志双写**：内存环形缓冲供前端增量拉取（cursor 语义），同时落盘
  ``debug_job_dir/<job_id>.log``（data/ 不入库），进程异常退出后仍可回看。
"""
from __future__ import annotations

import logging
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from app import errors
from app.config import ROOT, Settings, resolve_path
from app.schemas.debug import DebugTaskRequest

logger = logging.getLogger(__name__)

STATUS_PENDING = "PENDING"
STATUS_RUNNING = "RUNNING"
STATUS_SUCCEEDED = "SUCCEEDED"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"
ACTIVE_STATUSES = (STATUS_PENDING, STATUS_RUNNING)
FINISHED_STATUSES = (STATUS_SUCCEEDED, STATUS_FAILED, STATUS_CANCELLED)

MAX_LOG_LINES = 5000
MAX_RETAINED_JOBS = 20

TRAIN_CONFIG = "configs/train.yaml"
CLASSES_CONFIG = "configs/classes.yaml"


def build_command(req: DebugTaskRequest, python_executable: str | None = None) -> list[str]:
    """把结构化参数翻译成命令行（仓库根为 cwd）。"""
    python = python_executable or sys.executable
    cmd = [python, "-u"]

    if req.kind == "train":
        cmd += ["scripts/train.py", "--config", TRAIN_CONFIG, "--classes", CLASSES_CONFIG]
        if req.epochs is not None:
            cmd += ["--epochs", str(req.epochs)]
        if req.batch is not None:
            cmd += ["--batch", str(req.batch)]
        if req.imgsz is not None:
            cmd += ["--imgsz", str(req.imgsz)]
        if req.device:
            cmd += ["--device", req.device]
        if req.resume:
            cmd.append("--resume")
        if req.allow_random_split:
            cmd.append("--allow-random-split")
        return cmd

    if req.kind == "evaluate":
        cmd += [
            "scripts/evaluate.py",
            "--config",
            TRAIN_CONFIG,
            "--classes",
            CLASSES_CONFIG,
            "--split",
            req.split,
        ]
        if req.weights:
            cmd += ["--weights", req.weights]
        if req.allow_random_split:
            cmd.append("--allow-random-split")
        return cmd

    # export
    cmd += ["scripts/export_model.py", "--config", TRAIN_CONFIG, "--head", req.head]
    if req.imgsz is not None:
        cmd += ["--imgsz", str(req.imgsz)]
    if req.weights:
        cmd += ["--weights", req.weights]
    if req.no_dynamic:
        cmd.append("--no-dynamic")
    return cmd


@dataclass
class DebugJob:
    job_id: str
    kind: str
    params: dict
    command: list[str]
    status: str = STATUS_PENDING
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    error: str | None = None
    total_lines: int = 0
    lines: list[str] = field(default_factory=list)

    def add_line(self, text: str, max_lines: int = MAX_LOG_LINES) -> None:
        self.lines.append(text)
        self.total_lines += 1
        if len(self.lines) > max_lines:
            del self.lines[: len(self.lines) - max_lines]

    def slice_lines(self, cursor: int) -> tuple[list[str], int]:
        """返回 (新增日志行, 下一个 cursor)。cursor 用绝对行号，容忍缓冲已淘汰的老行。"""
        base = self.total_lines - len(self.lines)
        start = max(0, cursor - base)
        return self.lines[start:], self.total_lines

    @property
    def duration_seconds(self) -> float:
        end = self.finished_at or time.time()
        return round(max(end - (self.started_at or self.created_at), 0.0), 1)

    def to_dict(self, cursor: int | None = None) -> dict:
        data = {
            "job_id": self.job_id,
            "kind": self.kind,
            "params": self.params,
            "command": self.command,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "exit_code": self.exit_code,
            "error": self.error,
            "total_lines": self.total_lines,
            "log_file": f"{self.job_id}.log",
        }
        if cursor is not None:
            lines, next_cursor = self.slice_lines(cursor)
            data["lines"] = lines
            data["next_cursor"] = next_cursor
        return data


class DebugJobManager:
    def __init__(
        self,
        settings: Settings,
        command_builder=build_command,
        max_retained: int = MAX_RETAINED_JOBS,
    ):
        self._settings = settings
        self._build = command_builder
        self._max_retained = max_retained
        self._jobs: OrderedDict[str, DebugJob] = OrderedDict()
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.RLock()
        self._job_dir = resolve_path(settings.debug_job_dir)

    # -- 对外接口 ---------------------------------------------------------

    def start(self, req: DebugTaskRequest) -> DebugJob:
        with self._lock:
            self._prune_locked()
            running = sum(1 for j in self._jobs.values() if j.status in ACTIVE_STATUSES)
            if running >= self._settings.debug_max_running_jobs:
                raise errors.too_many_requests(
                    f"已有 {running} 个任务在运行（上限 "
                    f"{self._settings.debug_max_running_jobs}），请先停止或等待结束"
                )
            command = self._build(req)
            job = DebugJob(
                job_id=f"dbg-{secrets.token_hex(6)}",
                kind=req.kind,
                params=req.model_dump(exclude_none=True),
                command=command,
            )
            self._jobs[job.job_id] = job
        self._spawn(job)
        return job

    def get(self, job_id: str) -> DebugJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self, job_id: str, cursor: int | None = None) -> dict:
        """在锁内取任务快照：避免与日志写入线程交错时算出错位的 cursor。"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise errors.not_found(f"任务不存在: {job_id}")
            return job.to_dict(cursor=cursor)

    def list(self) -> list[dict]:
        with self._lock:
            # 新的在前；日志正文不在列表里返回，避免一次拉几百 KB
            return [job.to_dict() for job in reversed(list(self._jobs.values()))]

    def stop(self, job_id: str) -> DebugJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise errors.not_found(f"任务不存在: {job_id}")
            if job.status not in ACTIVE_STATUSES:
                raise errors.bad_request(f"任务已结束（{job.status}），无需停止")
            job.status = STATUS_CANCELLED
            job.add_line("[调试台] 收到停止请求，正在结束进程树…")
            proc = self._procs.get(job_id)
        if proc is not None:
            _kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except Exception:
                logger.warning("调试任务 %s 停止后仍未退出", job_id)
            with self._lock:
                job.finished_at = job.finished_at or time.time()
        else:
            with self._lock:
                job.finished_at = time.time()
        logger.info("调试任务已停止 job=%s kind=%s", job_id, job.kind)
        return job

    def log_text(self, job_id: str) -> str:
        """取完整日志：优先读落盘文件（内存缓冲会淘汰老行）。"""
        job = self.get(job_id)
        if job is None:
            raise errors.not_found(f"任务不存在: {job_id}")
        path = self._job_dir / f"{job_id}.log"
        if path.exists():
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                logger.warning("读取任务日志失败 %s: %s", path, exc)
        return "\n".join(job.lines)

    def log_file(self, job_id: str) -> Path | None:
        """返回该任务落盘的日志文件路径（存在时），供接口层流式返回；
        不存在时返回 None（调用方退回内存缓冲）。"""
        with self._lock:
            if job_id not in self._jobs:
                raise errors.not_found(f"任务不存在: {job_id}")
        path = self._job_dir / f"{job_id}.log"
        return path if path.exists() else None

    def shutdown(self) -> None:
        """服务关闭时结束所有在跑任务，避免残留训练进程。"""
        with self._lock:
            procs = list(self._procs.items())
            for job_id, job in self._jobs.items():
                if job.status in ACTIVE_STATUSES:
                    job.status = STATUS_CANCELLED
                    job.error = "服务关闭"
        for job_id, proc in procs:
            logger.warning("服务关闭：结束调试任务 %s", job_id)
            _kill_tree(proc)

    # -- 内部实现 ---------------------------------------------------------

    def _spawn(self, job: DebugJob) -> None:
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        popen_kwargs: dict = {
            "cwd": str(ROOT),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        if os.name == "nt":
            # 独立进程组：停止时才能用 taskkill /T 结束整棵进程树
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(job.command, **popen_kwargs)  # noqa: S603 - argv 由白名单拼装
        except Exception as exc:
            with self._lock:
                job.status = STATUS_FAILED
                job.error = f"启动子进程失败: {exc}"
                job.finished_at = time.time()
                job.add_line(f"[调试台] 启动失败: {exc}")
            logger.exception("调试任务启动失败 job=%s", job.job_id)
            return

        with self._lock:
            job.status = STATUS_RUNNING
            job.started_at = time.time()
            job.add_line(
                f"[调试台] 已启动 {job.kind}：{' '.join(job.command)}（cwd={ROOT}）"
            )
            self._procs[job.job_id] = proc
        threading.Thread(target=self._pump, args=(job, proc), daemon=True).start()
        logger.info("调试任务已启动 job=%s kind=%s pid=%s", job.job_id, job.kind, proc.pid)

    def _pump(self, job: DebugJob, proc: subprocess.Popen) -> None:
        """读取子进程输出：写内存缓冲 + 落盘，进程结束后回填状态。"""
        log_path = self._job_dir / f"{job.job_id}.log"
        try:
            self._job_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.warning("创建调试日志目录失败 %s: %s", self._job_dir, exc)

        try:
            with log_path.open("w", encoding="utf-8", errors="replace") as fh:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    text = raw.rstrip("\r\n")
                    with self._lock:
                        job.add_line(text)
                    fh.write(raw if raw.endswith("\n") else raw + "\n")
                    fh.flush()
        except Exception as exc:
            logger.warning("读取调试任务输出失败 job=%s: %s", job.job_id, exc)
        finally:
            try:
                code = proc.wait(timeout=30)
            except Exception:
                code = None
            with self._lock:
                self._procs.pop(job.job_id, None)
                job.exit_code = code
                job.finished_at = time.time()
                if job.status == STATUS_CANCELLED:
                    pass  # 停止请求已定稿，不覆盖
                elif code == 0:
                    job.status = STATUS_SUCCEEDED
                else:
                    job.status = STATUS_FAILED
                    job.error = f"进程退出码 {code}" if code is not None else "进程状态未知"
                if job.status == STATUS_SUCCEEDED:
                    job.add_line("[调试台] 任务完成（退出码 0）")
                elif job.status == STATUS_FAILED:
                    job.add_line(f"[调试台] 任务失败：{job.error}")
                else:
                    job.add_line("[调试台] 任务已停止")
            logger.info(
                "调试任务结束 job=%s status=%s exit=%s", job.job_id, job.status, code
            )

    def _prune_locked(self) -> None:
        """保留最近 max_retained 个任务，超出时淘汰最早的已结束任务。"""
        while len(self._jobs) > self._max_retained:
            for job_id, job in list(self._jobs.items()):
                if job.status in FINISHED_STATUSES:
                    del self._jobs[job_id]
                    break
            else:
                return  # 全是运行中的任务，不淘汰


def _kill_tree(proc: subprocess.Popen) -> None:
    """结束整棵进程树（各平台分别处理，失败只记日志）。"""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
            return
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except Exception:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception as exc:
        logger.warning("结束进程树失败 pid=%s: %s", proc.pid, exc)
        try:
            proc.terminate()
        except Exception:
            pass
