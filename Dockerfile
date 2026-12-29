# 行李箱部件识别服务 · 生产镜像（CPU + ONNX Runtime）
#
# 构建：docker build -t suitcase-api .
#       国内网络换 pip 源：docker build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple -t suitcase-api .
# 运行：docker compose up -d --build（推荐，见 docker-compose.yml）
#
# 设计约束（对应 README「部署要点」/设计文档第 8 节）：
# 1) 只打包推理运行所需（app/ + configs/）：训练脚本、数据集、docs 与权重均不入镜像，
#    权重在运行时以只读卷挂载（.dockerignore 已排除 models/）；
# 2) 批量任务状态存进程内存：固定单 worker（--workers 1），多实例需先引入共享存储；
# 3) 调试台能拉起训练脚本且接口无鉴权：镜像层默认 SUITCASE_DEBUG_PAGE_ENABLED=false。
#    镜像 ENV 属进程环境变量（优先级高于挂载进容器的 .env 文件），确需开启请用
#    compose environment 或 docker run -e 覆盖。

FROM python:3.12-slim

# PYTHONUNBUFFERED：uvicorn 日志实时进 docker logs（不落盘，由 journald/日志收集承接）
# PYTHONDONTWRITEBYTECODE：compose 以 read_only 根文件系统运行，不尝试写 __pycache__
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SUITCASE_DEBUG_PAGE_ENABLED=false

# pip 安装源做成构建参数：默认官方源，国内网络构建时用 --build-arg 换清华镜像
ARG PIP_INDEX_URL=https://pypi.org/simple

WORKDIR /app

# onnxruntime 依赖 libgomp.so.1（slim 基础镜像不带，必须补装）；
# Pillow / numpy / onnxruntime 的 manylinux wheel 自带其余 so，无需其他 apt 包
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 先装依赖再拷代码：requirements 未变时命中 Docker 层缓存，代码改动不触发重装
COPY requirements.txt ./
RUN python -m pip install --index-url "$PIP_INDEX_URL" -r requirements.txt

# 应用代码与类别体系配置（configs/classes.yaml 是 V1.7 15 类体系的权威来源）
COPY app/ ./app/
COPY configs/ ./configs/

# 运行期产物目录（难例库 data/hard_examples、批量任务状态 data/batch_jobs）：
# 生产用卷挂载持久化，这里预建目录并交给非 root 运行用户
RUN mkdir -p /app/data \
    && useradd --system --create-home --shell /usr/sbin/nologin suitcase \
    && chown -R suitcase:suitcase /app
USER suitcase

EXPOSE 8000

# 健康检查走业务接口 /api/v1/health；start_period 覆盖模型加载 + 启动预热
# （SUITCASE_WARMUP_ENABLED 默认开，ONNX 首跑的 arena/线程池初始化）耗时
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4); sys.exit(0 if r.status == 200 else 1)"]

# 单 worker 硬约束：批量任务状态存进程内存，--workers N 会让提交与轮询命中
# 不同进程（README「部署要点」）；扩容靠多实例 + 共享存储（设计文档 7.4 任务队列阶段）
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
