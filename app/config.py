"""服务配置。

所有配置可用环境变量 `SUITCASE_` 前缀覆盖（也支持 .env 文件），例如：

    SUITCASE_BACKEND=onnx
    SUITCASE_MODEL_PATH=models/suitcase-parts-v1/weights/model.onnx
    SUITCASE_CONF_THRESHOLD=0.3
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# PyInstaller 冻结环境标记（suitcase-api.spec 打包后为 True）
FROZEN = bool(getattr(sys, "frozen", False))

# 部署根目录：源码运行 = 仓库根（app/config.py 的上一级）；冻结后 = 可执行文件所在目录。
# 放 exe 同级的 models/、data/、.env 等运行期文件都以这里为基准，
# debug 页展示相对路径（relative_to(ROOT)）也依赖这一语义。
ROOT = (
    Path(sys.executable).resolve().parent
    if FROZEN
    else Path(__file__).resolve().parent.parent
)

# 打包内置只读资源根目录：源码运行同 ROOT；PyInstaller 把 datas 解包到 sys._MEIPASS
# （onedir 模式为 <exe目录>/_internal），configs/classes.yaml 等内置文件从这里兜底读取
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", ROOT))


def resolve_path(p: str | Path) -> Path:
    """相对路径依次按 CWD → 部署根目录（ROOT）→ 打包内置资源（BUNDLE_ROOT）解析。

    源码运行时 ROOT 与 BUNDLE_ROOT 都是仓库根，行为与旧实现一致；
    冻结后 ROOT 为 exe 所在目录、BUNDLE_ROOT 为 sys._MEIPASS（_internal/），
    这样 models/、data/ 落在可执行文件同级（可读写、可整体拷贝迁移），
    而随包内置的 configs/ 从解包目录兜底读取。
    """
    path = Path(p)
    # 绝对路径原样返回，不做任何解析
    if path.is_absolute():
        return path
    # 1) 先按 CWD 找：服务/测试可能从任意目录启动，CWD 下确实存在该文件时以它为准
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path
    # 2) 部署根目录：已存在的 models/ 等资源优先于此；不存在的输出路径（首次写
    #    data/ 下的难例库、批量任务状态）也落在部署根，不会写进只读的 _internal
    root_path = ROOT / path
    if root_path.exists():
        return root_path
    # 3) 打包内置资源：configs/classes.yaml 等只存在于 sys._MEIPASS，源码运行二者相同
    if BUNDLE_ROOT != ROOT:
        bundle_path = BUNDLE_ROOT / path
        if bundle_path.exists():
            return bundle_path
    # 都不存在则回退部署根目录：源码运行即仓库根，保持旧行为
    return root_path


def relative_to_root(path: Path) -> str:
    """展示用路径：位于部署根目录（ROOT）下时返回相对 POSIX 路径，否则原样返回字符串。"""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SUITCASE_", env_file=".env", extra="ignore")

    # ---- 模型与推理 ----
    # auto：按模型文件后缀选择；找不到模型文件时回退 mock（便于无权重开发联调）
    backend: Literal["auto", "ultralytics", "onnx", "mock"] = "auto"
    model_path: str = ""
    # 留空时依次取模型目录 meta.json 的 version、目录名
    model_version: str = ""
    classes_file: str = "configs/classes.yaml"
    device: str = "auto"  # auto / cpu / cuda / cuda:0
    conf_threshold: float = 0.25
    iou_threshold: float = 0.7
    # 推理分辨率默认 1,280 起步（设计文档 V1.2 4.4/11）
    inference_image_size: int = 1280
    # 同时执行推理的图片数上限（设计文档 V1.2 7.4：全局信号量，GPU 建议 1~2）。
    # 注意：ultralytics 后端的 YOLO predictor 内部自带线程锁，并发请求在库内
    # 串行执行（正确性无损，吞吐不随该值提升）；真并行只发生在 ONNX 后端
    # （session.run 线程安全）与解码/落盘等流水线阶段
    inference_concurrency: int = 2
    # 启动期推理预热（默认开）：dummy 图完整跑几次 detect，把 ORT/torch 首跑的
    # 一次性成本（arena 扩容、内核选择、线程池启动）从第一个请求挪到服务启动期。
    # 预热次数固定 2 次（首次付初始化、第二次近似稳态供日志对照），无部署级
    # 调参需求，故不另设 warmup_runs 配置项
    warmup_enabled: bool = True
    # 部件-箱体几何关联（设计文档 V1.2 4.5：第二版能力，规则先行实现，默认关闭）
    associate: bool = False
    # 两阶段裁剪检测（设计文档 V1.3 4.4：职责解耦——一阶段大目标、二阶段裁剪小目标，默认关闭）
    two_stage: bool = False
    # 两阶段裁剪时主体框外扩比例（设计文档 V1.3 4.4：10%~20%）
    crop_pad_ratio: float = 0.15

    # ---- 输入规格（设计文档 7.2）----
    max_upload_mb: float = 20.0
    max_image_long_side: int = 6000
    # 解码前像素总数上限（内存防护）：纯色 PNG 能用小体积声明巨大尺寸，
    # 长边校验在解码后的话，先解码上亿像素已是数百 MB 内存尖峰
    max_image_pixels: int = 80_000_000
    # 超长边时按配置压缩；False 则直接拒绝
    downscale_oversize: bool = True
    # 分辨率建议下限（设计文档 7.2：长边 >= 1280），仅告警不拒绝
    min_image_long_side: int = 1280

    # ---- 难例回流（设计文档 V1.2 5.5：一期触发捕获 + 落盘）----
    hard_example_capture: bool = True
    hard_example_dir: str = "data/hard_examples"

    # ---- 批量接口（设计文档 7.1、V1.3 7.1/7.2/7.4）----
    batch_max_images: int = 100
    # 批量请求体上限（设计文档 V1.3 7.2：网关为第一道防线，应用层兜底校验）
    batch_max_request_mb: float = 50.0
    # Worker 拉取单张图片（http 引用）的超时秒数
    batch_fetch_timeout_seconds: float = 30.0
    # 批量/路径识别接口 http(s) 引用允许解析到环回/私网地址（内网对象存储是文档化用法）；
    # 链路本地（含云元数据 169.254.169.254）/组播/保留地址无论开关一律拒绝。
    # 生产建议设 false：环回与私网目标一律拒绝（SSRF 防护），重定向每跳同样检查
    batch_url_allow_private_ip: bool = True
    # 允许批量/路径识别接口引用的本地目录白名单（V1.3 7.1：仅接收对象存储 URL / 内网共享路径）；
    # 空 = 禁止本地路径引用（防任意文件读取）
    batch_local_dir: str = ""
    batch_max_active_jobs: int = 4
    # 任务结果保留 24 小时（设计文档 V1.2 7.4）
    job_ttl_seconds: int = 86400
    # 任务状态落盘目录：重启后未完成任务置 FAILED（原因：服务重启）
    batch_state_dir: str = "data/batch_jobs"

    # ---- 调试台（本地开发工具，非对外业务能力）----
    # 调试页可浏览数据集图片、用任意阈值试跑推理，还能触发训练/评估/导出脚本；
    # 当前阶段接口无鉴权（设计文档 7.2），生产部署务必设 false。
    # 另有本机限制兜底：非回环客户端访问调试接口一律 403（见 app/api/debug.py），
    # 反向代理透传的 X-Forwarded-For 含远程地址时同样拒绝；
    # 确需远程使用才设 SUITCASE_DEBUG_ALLOW_REMOTE=true
    debug_page_enabled: bool = True
    debug_allow_remote: bool = False
    # 调试页数据集根目录；空 = 读 configs/train.yaml 的 dataset.root（缺省 datasets）
    debug_dataset_dir: str = ""
    # 脚本任务日志落盘目录（data/ 不入库，仅用于事后排查）
    debug_job_dir: str = "data/debug_jobs"
    # 同时运行的脚本任务上限：训练会吃满 GPU/CPU，默认只允许 1 个
    debug_max_running_jobs: int = 1

    # ---- 其他 ----
    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        """单图上传上限的字节数：由 max_upload_mb 换算，供 413 校验直接与字节数比较。"""
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def batch_max_request_bytes(self) -> int:
        """批量请求体上限的字节数：由 batch_max_request_mb 换算，供 413 校验直接与字节数比较。"""
        return int(self.batch_max_request_mb * 1024 * 1024)
