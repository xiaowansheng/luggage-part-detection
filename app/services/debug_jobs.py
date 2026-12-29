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
from app.config import FROZEN, ROOT, Settings, resolve_path
from app.schemas.debug import DebugTaskRequest

logger = logging.getLogger(__name__)

STATUS_PENDING = "PENDING"  # 已登记、子进程尚未拉起
STATUS_RUNNING = "RUNNING"  # 子进程运行中
STATUS_SUCCEEDED = "SUCCEEDED"  # 正常退出（退出码 0）
STATUS_FAILED = "FAILED"  # 非零退出 / 启动失败 / 状态未知
STATUS_CANCELLED = "CANCELLED"  # 用户停止或服务关闭时终止
ACTIVE_STATUSES = (STATUS_PENDING, STATUS_RUNNING)  # 占用并发额度、可被停止的状态
FINISHED_STATUSES = (STATUS_SUCCEEDED, STATUS_FAILED, STATUS_CANCELLED)  # 终态，只参与保留数淘汰

MAX_LOG_LINES = 5000  # 内存日志环形缓冲上限（行）：防止长训练把任务对象撑爆
MAX_RETAINED_JOBS = 20  # 任务元数据保留上限（个）：超出时淘汰最早的已结束任务

TRAIN_CONFIG = "configs/train.yaml"  # 三个脚本共用的训练配置（仓库相对路径，子进程 cwd 固定为 ROOT）
CLASSES_CONFIG = "configs/classes.yaml"  # 类别定义配置


def build_command(req: DebugTaskRequest, python_executable: str | None = None) -> list[str]:
    """把结构化参数翻译成命令行（仓库根为 cwd）。

    PyInstaller 打包版不含 scripts/ 与训练依赖（torch/ultralytics 已排除），
    且 sys.executable 是服务自身而非 Python 解释器，因此直接拒绝而不是拉起
    一个必然失败的子进程。
    """
    if FROZEN:
        raise errors.bad_request(
            f"打包版仅含推理服务，不包含训练/评估/导出脚本与训练依赖，无法启动 {req.kind} 任务；"
            "请在源码环境使用该功能"
        )
    python = python_executable or sys.executable  # 允许注入解释器（测试/venv 场景）
    cmd = [python, "-u"]  # -u：子进程不缓冲 stdout/stderr，日志实时可见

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
    """单个脚本任务的状态与内存日志缓冲；持久化的只有落盘日志文件。

    ``lines`` 是环形缓冲，只留最近 MAX_LOG_LINES 行；``total_lines`` 记录历史
    累计行数，两者配合实现 cursor 增量拉取（见 slice_lines）。
    """

    job_id: str  # 形如 dbg-<hex12>；同时是落盘日志文件名（<job_id>.log）
    kind: str  # train / evaluate / export（白名单，见 build_command）
    params: dict  # 请求参数快照（exclude_none），供任务列表回显
    command: list[str]  # 服务端拼装的完整 argv（不经 shell，防注入）
    status: str = STATUS_PENDING
    created_at: float = field(default_factory=time.time)  # Unix 时间戳（秒）
    started_at: float | None = None  # 子进程拉起成功的时间；启动失败保持 None
    finished_at: float | None = None  # 进入终态的时间
    exit_code: int | None = None  # 子进程退出码；超时未等到时为 None
    error: str | None = None  # 失败原因（启动失败 / 非零退出码 / 服务关闭）
    total_lines: int = 0  # 历史累计日志行数（含已淘汰的行）＝cursor 增量的基准
    lines: list[str] = field(default_factory=list)  # 最近日志环形缓冲（≤MAX_LOG_LINES 行）

    def add_line(self, text: str, max_lines: int = MAX_LOG_LINES) -> None:
        """追加一行日志；超出 max_lines 时从头部淘汰旧行，``total_lines`` 只增不减。"""
        self.lines.append(text)
        self.total_lines += 1
        # 环形缓冲只删缓冲列表，不影响 total_lines，cursor 语义不受淘汰影响
        if len(self.lines) > max_lines:
            del self.lines[: len(self.lines) - max_lines]

    def slice_lines(self, cursor: int) -> tuple[list[str], int]:
        """返回 (新增日志行, 下一个 cursor)。cursor 用绝对行号，容忍缓冲已淘汰的老行。"""
        base = self.total_lines - len(self.lines)
        start = max(0, cursor - base)
        return self.lines[start:], self.total_lines

    @property
    def duration_seconds(self) -> float:
        """任务耗时（秒，一位小数）：运行中实时增长；尚未启动则从创建时刻起算。"""
        end = self.finished_at or time.time()
        return round(max(end - (self.started_at or self.created_at), 0.0), 1)

    def to_dict(self, cursor: int | None = None) -> dict:
        """序列化为接口响应 dict；传 cursor 时额外携带增量日志行与下一个 cursor。"""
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
            "log_file": f"{self.job_id}.log",  # 相对 debug_job_dir 的日志文件名
        }
        if cursor is not None:
            lines, next_cursor = self.slice_lines(cursor)
            data["lines"] = lines
            data["next_cursor"] = next_cursor
        return data


class DebugJobManager:
    """脚本任务管理器：并发限额、进程生命周期、日志缓冲与落盘的唯一归属。

    任务表 / 进程表的全部读写都在 ``self._lock`` 内；子进程拉起、杀进程树、
    日志逐行读取等耗时操作放在锁外，避免阻塞接口线程。
    """

    def __init__(
        self,
        settings: Settings,
        command_builder=build_command,
        max_retained: int = MAX_RETAINED_JOBS,
    ):
        """初始化任务表与日志目录；command_builder / max_retained 可注入，便于测试替换。

        Args:
            settings: 服务配置（读取 debug_job_dir 与 debug_max_running_jobs）。
            command_builder: argv 构造函数，默认 build_command。
            max_retained: 任务元数据保留上限（个）。
        """
        self._settings = settings
        self._build = command_builder
        self._max_retained = max_retained
        # job_id -> 任务；插入序即创建序，淘汰时从头找最早的已结束任务
        self._jobs: OrderedDict[str, DebugJob] = OrderedDict()
        self._procs: dict[str, subprocess.Popen] = {}  # job_id -> 存活中的子进程句柄
        self._lock = threading.RLock()  # 任务表唯一锁；可重入以容忍锁内嵌套调用
        self._job_dir = resolve_path(settings.debug_job_dir)

    # -- 对外接口 ---------------------------------------------------------

    def start(self, req: DebugTaskRequest) -> DebugJob:
        """登记并启动一个脚本任务；并发达到上限时抛 429。

        并发额度检查、淘汰与登记放在同一临界区：检查通过到登记之间不能有缝隙，
        否则两个并发请求可能同时通过检查、双双启动。
        """
        with self._lock:
            self._prune_locked()  # 先淘汰已结束任务腾坑，避免「满的是死任务」被误判为超限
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
        # 在锁外拉起子进程：Popen 与进程组创建有开销，不阻塞其他请求
        self._spawn(job)
        return job

    def get(self, job_id: str) -> DebugJob | None:
        """按 job_id 取任务对象；不存在返回 None（是否报 404 由调用方决定）。"""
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
        """全部任务的摘要列表（新的在前），不含日志正文。"""
        with self._lock:
            # 新的在前；日志正文不在列表里返回，避免一次拉几百 KB
            return [job.to_dict() for job in reversed(list(self._jobs.values()))]

    def stop(self, job_id: str) -> DebugJob:
        """停止运行中的任务：结束整棵进程树、任务置 CANCELLED；已结束的任务报 400。"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise errors.not_found(f"任务不存在: {job_id}")
            if job.status not in ACTIVE_STATUSES:
                raise errors.bad_request(f"任务已结束（{job.status}），无需停止")
            # 先定稿 CANCELLED 再杀进程：pump 线程看到 CANCELLED 就不会改判 SUCCEEDED/FAILED
            job.status = STATUS_CANCELLED
            job.add_line("[调试台] 收到停止请求，正在结束进程树…")
            proc = self._procs.get(job_id)
        # 杀进程树与等待退出放在锁外：taskkill/killpg 加 wait 可能拖上十几秒
        if proc is not None:
            _kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except Exception:
                logger.warning("调试任务 %s 停止后仍未退出", job_id)
            with self._lock:
                # pump 线程可能已回填更早的真实时间，不覆盖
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
            # 锁内只取快照并把状态定稿，杀进程放锁外（同 stop 的取舍）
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
        """拉起子进程并启动日志泵线程；启动失败就地置 FAILED，不抛异常（前置：job 已登记）。"""
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"  # 关闭子进程输出缓冲：日志必须实时可见，否则前端像卡死
        env["PYTHONIOENCODING"] = "utf-8"  # Windows 控制台默认 GBK，统一 UTF-8 防中文日志乱码

        popen_kwargs: dict = {
            "cwd": str(ROOT),  # 脚本按仓库相对路径找 configs/models，固定在根目录运行
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,  # stderr 并入 stdout：单一日志流，行序不乱
            "stdin": subprocess.DEVNULL,  # 脚本无需交互输入，也防止它读到宿主进程的 stdin
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",  # 偶发非 UTF-8 字节时替换显示而非让读取崩溃
            "bufsize": 1,  # 行缓冲：逐行实时读取，配合上面的 PYTHONUNBUFFERED
            "env": env,
        }
        if os.name == "nt":
            # 独立进程组：停止时才能用 taskkill /T 结束整棵进程树
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            # 新会话（新进程组）：停止时 killpg 一次发给整组，不会误伤本服务进程
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(job.command, **popen_kwargs)  # noqa: S603 - argv 由白名单拼装
        except Exception as exc:
            # Popen 失败（如解释器缺失）直接定稿，避免任务永远停在 RUNNING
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
        # daemon=True：日志线程不阻塞服务退出，残留进程由 shutdown 兜底清理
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
                for raw in proc.stdout:  # 逐行阻塞读取，直到进程退出、管道关闭
                    text = raw.rstrip("\r\n")
                    with self._lock:
                        job.add_line(text)  # 内存环形缓冲，供 cursor 增量拉取
                    # 落盘尽量保留原始行（补缺失的换行）；每行都 flush，进程被杀后日志也不缺尾部
                    fh.write(raw if raw.endswith("\n") else raw + "\n")
                    fh.flush()
        except Exception as exc:
            logger.warning("读取调试任务输出失败 job=%s: %s", job.job_id, exc)
        finally:
            try:
                # 管道关闭后再等进程真正退出（最多 30s），拿到退出码才能定稿状态
                code = proc.wait(timeout=30)
            except Exception:
                code = None  # 等不到退出码（如强杀卡住）：按「状态未知」处理
            with self._lock:
                self._procs.pop(job.job_id, None)  # 进程已结束，句柄清理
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
        return  # 已退出，无需再动手
    try:
        if os.name == "nt":
            # /T 连带子进程（dataloader worker 等）一起结束，/F 强制；
            # check=False：进程可能刚好自己退出，taskkill 报错不必当失败
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
            return
        # _spawn 时 start_new_session 让子进程自成一个进程组，killpg 一次发给整组
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=5)  # 先给 5s 优雅退出，超时才升级 SIGKILL
        except Exception:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass  # 进程/进程组已不存在：竞态下视为已停止
    except Exception as exc:
        logger.warning("结束进程树失败 pid=%s: %s", proc.pid, exc)
        try:
            proc.terminate()  # 兜底：至少把父进程自己结束掉
        except Exception:
            pass
