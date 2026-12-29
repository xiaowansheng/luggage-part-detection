# 行李箱部件识别系统（纯 RGB）

基于普通彩色图像的行李箱部件目标检测系统：输入 RGB 图片，输出每个部件的类别、
边界框与置信度。技术方案见 [docs/设计文档.md](docs/设计文档.md)。

- 核心模型：YOLO26n 目标检测（ultralytics >= 8.4 训练，ONNX Runtime 部署）
- 服务框架：Python + FastAPI
- 类别体系（V1.7）：15 类，全部在 `configs/classes.yaml` 同一张表中，由同一目标检测模型训练与输出
  （`nc=15`；按旧 7 类训练的权重必须重训）
  - 部件/载体 6 类（`id` 0~5）：`suitcase_body`、`telescopic_handle`、`fixed_handle`、
    `suitcase_wheel`、`luggage_tag`、`luggage_tray`（行李框/托盘）
  - 整箱/包裹标签分类 9 类（`label_id` 0~8）：`suitcase`、`backpack`、`duffel_tote`、
    `cardboard_box`、`wrapped_luggage`、`sack_plastic`、`tube_cylinder`、`oversized_special`、
    `other_unknown`。其中既有 `id` 6 的 `backpack` 与新标签是同一类，直接合并复用
    （`class_id` 6 / `label_id` 1，不重名不另建）；其余 8 类在表尾追加为 `id` 7~14。
    检测结果直接输出其 `class_id`/`class_name`（与部件框可重叠），定义见
    [docs/标签分类.md](docs/标签分类.md)
  - 标注与训练范围同为这 15 类；`fixed_handle`、`luggage_tray` 及 9 类标签分类
    暂不单独设指标线（观测项）

## 目录结构

```
├── configs/
│   ├── classes.yaml          # 统一类别体系（权威 ID/名称/颜色/标注规则，V1.7 共 15 类：6 部件/载体 + 9 整箱/包裹标签）
│   └── train.yaml            # 训练与评估配置
├── datasets/
│   ├── images/               # 原始图片（扁平放入，train.py 按批次自动划分）
│   └── labels/               # YOLO TXT 标注
├── models/<版本>/
│   ├── weights/best.pt       # 训练产物（不入库）
│   ├── weights/model.onnx    # 导出模型（不入库）
│   ├── meta.json             # 版本、类别映射、指标快照
│   └── eval_test.md          # 评估报告
├── scripts/
│   ├── train.py              # 训练（数据划分 -> 迁移学习 -> meta.json）
│   ├── evaluate.py           # 独立测试集评估（整体+分类别指标，对照目标线）
│   └── export_model.py       # 导出 ONNX 并自检（可选 one-to-many / end-to-end 双头）
├── app/                      # FastAPI 推理服务
│   ├── __main__.py           # 命令行入口（python -m app / PyInstaller 可执行文件共用）
│   ├── main.py               # 应用入口（统一错误结构、request_id 中间件）
│   ├── api/detect.py         # 单图（文件流/Base64）/ 批量（URL 列表）/ health / model info 路由
│   ├── api/labels.py         # 标签分类体系路由（GET /api/v1/label-categories）
│   ├── api/response.py       # 统一成功响应外壳 {code, message, data}（设计文档 7.1）
│   ├── api/debug.py          # 调试台接口（环境探测、数据集、参数覆盖推理、训练/评估/导出任务）
│   ├── static/debug.html     # 单文件调试页（无构建、无 CDN，随服务一起启动）
│   ├── services/detector.py  # ultralytics / onnx / mock 三种检测后端 + 两阶段裁剪检测（V1.3 4.4）+ 权重解析
│   ├── services/pipeline.py  # 单图推理流水线与启动预热（校验/推理/关联/难例/可视化 → 结构化结果）
│   ├── services/debug_*.py   # 调试台：环境探测、独立检测器缓存、脚本任务子进程管理
│   ├── services/batch.py     # 批量异步任务（URL 引用拉取、PARTIAL_SUCCESS 状态机、落盘、重启恢复、并发限制）
│   ├── services/fetcher.py   # 批量图片引用拉取（http(s) 下载 / 白名单内本地路径，V1.3 7.1）
│   ├── services/association.py    # 部件-箱体几何关联（V1.2 4.5）
│   ├── services/hard_examples.py  # 难例触发捕获与落盘（V1.2 5.5）
│   ├── schemas/detection.py  # 接口数据模型
│   └── utils/                # 图像校验、EXIF、letterbox 坐标还原、可视化、模型 meta
├── data/                     # 运行期产物（难例库 data/hard_examples、批量任务状态 data/batch_jobs，不入库）
└── tests/                    # pytest（无需模型权重即可运行）
```

## 快速开始

### 安装

**1. 创建虚拟环境**（`.venv/` 已在 `.gitignore` 中忽略，不入库）

推荐 **Python 3.12**：`torch`（ultralytics 的硬依赖）对 3.13 的轮子支持仍不完整，
用 3.13 容易在装 `requirements-train.txt` 时卡在编译。3.10 / 3.11 同样可用。
以下命令均在**仓库根目录**执行：

```bash
python -m venv .venv
```

激活（按你的终端选一条）：

| 终端 | 命令 |
| --- | --- |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| Git Bash | `source .venv/Scripts/activate` |
| macOS / Linux | `source .venv/bin/activate` |

PowerShell 若报「禁止运行脚本」，先在当前窗口执行一次
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`。
不想激活也可以直接用解释器绝对路径调用（Windows 为
`.venv\Scripts\python.exe`，macOS/Linux 为 `.venv/bin/python`）。

**2. 安装依赖**（已激活时用下面的命令；未激活则把 `python -m pip`
换成 `.venv\Scripts\python.exe -m pip`）

```bash
# 推理服务
python -m pip install -r requirements.txt
# 训练/评估/导出（含 ultralytics、onnxruntime，会连带安装推理依赖）
python -m pip install -r requirements-train.txt
# 开发与测试（会连带安装推理依赖）
python -m pip install -r requirements-dev.txt
```

自定义安装源（国内网络慢时）：

```bash
python -m pip install -r requirements-train.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

注意用 `python -m pip` 而不是裸 `pip`——裸 `pip` 可能指向全局 Python，
装完后服务仍报 `ModuleNotFoundError`。验证当前环境是否正确：

```bash
python -c "import sys; print(sys.executable)"
# 应输出仓库内 .venv 下的解释器路径
```

### 启动推理服务

```bash
# 用 python -m 调用，未激活环境时也能确保用的是 .venv 里的 uvicorn
# 本机调试绑 127.0.0.1；确需局域网访问才用 --host 0.0.0.0
# （调试台无论绑哪个地址都仅限本机访问，见下文）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

未找到模型文件时自动回退 **mock 后端**（确定性假检测），便于无权重时联调接口；
Swagger 文档：http://127.0.0.1:8000/docs

### 调试台

服务启动后直接打开 **http://127.0.0.1:8000/debug**（同端口，不用另起前端工程）：

| 页签 | 能做什么 |
| --- | --- |
| 推理调试 | 上传（可多选）或点选数据集样本，实时改 conf / iou / imgsz / 两阶段裁剪 / 部件关联；画布叠加预测框与 GT 虚线框，附 IoU≥0.5 匹配的逐类 TP / 漏检 / 误检与整体 P/R；单击画布即自动展开预览窗口（滚轮以鼠标位置为锚缩放 / 拖拽平移 / 1:1 / 适应 / GT·预测开关 / ←→ 上一张下一张并显示当前位置），「结果图 / 原图」切换不新开窗口；画布右上角 ‹ › 可直接翻上一张/下一张 |
| 批量推理 | 上传多图或在数据集页点「＋」攒队列，按当前参数逐张推理：逐图检测数 / 各类计数 / 耗时，带 GT 样本给逐图 TP·FP·FN 与整体 P/R 汇总，可导出 CSV；点任意一行回画布复查（当前行高亮，画布右上角 ‹ › 与查看器内 ←→ 均可翻整个队列） |
| 训练 · 评估 · 导出 | 直接拉起 `scripts/train.py` / `evaluate.py` / `export_model.py`，实时日志、下载日志、停止任务 |
| 数据集 | 浏览 `datasets/` 图片与标注行数，点选即送进推理页，「⤢」放大看原图，「＋」加入批量队列 |
| 环境信息 | Python / 依赖版本、CUDA、数据集统计、`models/` 版本清单、训练配置与服务配置快照 |

几处刻意的取舍：

- **参数覆盖不碰线上检测器**：调试推理用 Settings 副本另建检测器并按参数签名缓存（默认最多 3 份），
  `app.state.detector` 的阈值永远是服务配置，调试不会串到正在对外服务的请求上；
- **调试推理不写难例库**：扫阈值会产生大量「边缘置信度」样本，写进去等于污染回流数据；
- **训练完不用重启**：点「重新发现模型」清空缓存并重扫 `models/*/weights/`，新权重立刻可试；
- **脚本任务只接受结构化参数**（kind + 数值 / 枚举），argv 由服务端拼接，不存在把输入当命令执行的通路；
  同时只允许 1 个任务在跑，避免两个训练抢同一个 `models/<版本>` 输出目录；
- **停止结束整棵进程树**：Windows 用 `taskkill /T`、POSIX 用 `killpg`，否则 dataloader worker 会变孤儿
  进程继续占显存。

调试台能读数据集图片、能拉起训练脚本，**生产部署请设 `SUITCASE_DEBUG_PAGE_ENABLED=false`**——关闭后
`/debug` 与 `/api/v1/debug/*` 都不会注册。此外调试接口默认**仅允许本机（回环）访问**，
远程客户端一律 403（第二道防线：忘记关闭时即使绑到 0.0.0.0，远程也进不来；
反向代理透传的 `X-Forwarded-For` 含远程地址时同样拒绝，代理不透传该头时请务必
关闭调试台。确需远程使用设 `SUITCASE_DEBUG_ALLOW_REMOTE=true`）。任务日志落在 `data/debug_jobs/<job_id>.log`（`data/` 不入库）。

### 训练自己的模型

端到端实操手册（环境准备 → 数据采集与标注 → 训练与调参 → 评估解读 → 导出与上线 → 常见问题）
见 [docs/训练指南.md](docs/训练指南.md)，速查如下：

```bash
# 1. 放数据：图片入 datasets/images/，YOLO TXT 标注入 datasets/labels/
#    文件名按拍摄批次命名（如 batch01_img0001.jpg），划分时会按批次分组，
#    避免相似帧泄漏到测试集；无批次前缀时脚本会退出并提示，
#    确认数据无相邻帧问题后可加 --allow-random-split
# 2. 训练（COCO 预训练权重 yolo26n.pt 已随仓库内置在根目录，无需下载；
#    换规模或权重损坏时的下载地址、镜像与校验见 docs/训练指南.md 1.3）
python scripts/train.py
#    换大规模做对比：m 权重（44 MB）同样随仓库内置，走 m 的独立配置
#    （除规模外与基线逐项一致，产物落 models/suitcase-parts-v1-yolo26m/）
python scripts/train.py --config configs/train-yolo26m.yaml
#    只想先跑通链路（1~2 个 epoch 验证环境与数据）：--epochs/--batch/--imgsz/--device
#    只覆盖本次运行，configs/train.yaml 的默认值不变
python scripts/train.py --epochs 2 --imgsz 640
# 3. 独立测试集评估（整体与分类别 P/R/AP、每张图平均耗时，
#    对照 configs/train.yaml 中的目标线）
python scripts/evaluate.py --split test
# 4. 导出 ONNX（CPU 部署；--head end-to-end 可导出无 NMS 端到端头）
python scripts/export_model.py
```

训练产物在 `models/suitcase-parts-v1/`；服务端 `auto` 后端会自动发现
`models/*/weights/` 下的 `model.onnx` / `best.pt`（优先 ONNX，取最新版本）。
重训同名实验时，`train.py` 会在训练与验证成功后清理上一轮的 `model.onnx`、
meta 中的 onnx 记录与旧评估报告——避免服务端继续加载与新 `best.pt` 不对应的
过期模型；训练中途失败则保留旧产物，线上仍可继续服务上一版。

## 接口

完整接口文档（含全部字段、请求/响应示例、错误码与配置清单）见 [docs/API.md](docs/API.md)。

| 接口 | 功能 |
| --- | --- |
| `POST /api/v1/detect` | 单图识别，同步返回；multipart 文件流或 JSON Base64 上传（V1.3 7.1）；`?visualize=true` 附带标注图 base64 |
| `POST /api/v1/detect/path` | 单图路径识别，同步返回；JSON 传入图片路径 / URL（不传图片文件），本地路径须在 `SUITCASE_BATCH_LOCAL_DIR` 白名单内（与批量接口共用拉取与 SSRF 策略）；`?visualize=true` 附带标注图 base64 |
| `POST /api/v1/detect/batch` | 批量任务（单次 ≤ 100 张），**仅接收图片 URL / 内网路径列表（JSON，不接收文件直传）**，返回 `job_id` |
| `GET /api/v1/detect/batch/{job_id}` | 查询批量任务进度、summary 与逐图结果（含失败图片独立错误码） |
| `GET /api/v1/health` | 健康检查 |
| `GET /api/v1/model/info` | 模型版本、统一类别体系（15 类：6 部件/载体 + 9 整箱/包裹标签，含两阶段 stage 分层）、运行配置 |
| `GET /api/v1/label-categories` | 由 `classes.yaml` 派生的 9 类整箱/包裹标签视图：`class_id`（6 及 7~14）、`label_id`（0~8）、英文标签、中文名、视觉核心依据、典型正样本 |

以下是本地调试图标（**非业务契约**，可用 `SUITCASE_DEBUG_PAGE_ENABLED=false` 整体关闭）：
`/api/v1/debug/env`、`/dataset/images|image|label`、`/infer`、`/detectors/reload`、
`/tasks`（训练 / 评估 / 导出任务与增量日志）。页面入口 `GET /debug`。

```bash
# 单图：multipart 文件流
curl -X POST "http://127.0.0.1:8000/api/v1/detect?visualize=true" \
     -H "X-Request-ID: req-demo-001" -F "file=@suitcase.jpg"

# 单图：JSON Base64
curl -X POST "http://127.0.0.1:8000/api/v1/detect" \
     -H "Content-Type: application/json" \
     -d '{"image_base64": "'$(base64 -w0 suitcase.jpg)'", "filename": "suitcase.jpg"}'

# 单图：按路径 / URL 识别（不传图片文件；本地路径须在 SUITCASE_BATCH_LOCAL_DIR 白名单内）
curl -X POST "http://127.0.0.1:8000/api/v1/detect/path?visualize=true" \
     -H "Content-Type: application/json" \
     -d '{"image_path": "datasets/images/batch01_img0001.jpg"}'

# 批量：仅图片 URL / 内网路径列表（由 Worker 异步拉取解码，V1.3 7.1）
curl -X POST "http://127.0.0.1:8000/api/v1/detect/batch" \
     -H "Content-Type: application/json" \
     -d '{"images": ["http://storage.local/imgs/001.jpg", "/mnt/share/imgs/002.jpg"]}'
```

响应统一为 `{code, message, data}`；`code` 与 HTTP 状态码语义一致：

| 状态码 | 场景 |
| --- | --- |
| 413 | 文件超过大小上限（默认 20 MB）、长边超限且未开启压缩，或像素总数超过上限（默认 8,000 万，解码前拦截） |
| 415 | 非 JPEG / PNG 格式 |
| 422 | 图片解码失败 / 请求参数校验失败 |
| 429 | 并发批量任务达到上限 |

`data.detections[]` 字段：`suitcase_id`（部件归属：0 = 未启用关联（默认）；
-1 = 无法判定，或 `luggage_tray` 及 9 类整箱/包裹标签（含 `backpack`）等不参与关联的类别；
1~N = 箱体编号）、`class_id`（0~5 部件/载体；6 为并入标签的 `backpack`；7~14 为其余整箱·包裹标签）/ `class_name`、
`confidence`、`bbox = [x1, y1, x2, y2]`（原图像素坐标）。
`data` 层级另有 `inference_time_ms`（纯模型推理耗时：仅模型前向，不含预处理与
后处理，ONNX/Ultralytics 后端口径一致）与 `total_time_ms`（服务端处理段耗时：
校验、解码、预处理、推理、后处理、结果构建与可视化（如请求）；不含请求体
读取/Base64 解码、响应校验与序列化、难例落盘，网络传输与序列化需在客户端/
网关侧另测）。完整字段见 Swagger 文档。

### 环境变量（前缀 `SUITCASE_`）

仓库根目录提供 `.env.example`，列出全部变量及默认值；复制后按需取消注释即可：

```bash
cp .env.example .env       # Windows cmd: copy .env.example .env
```

`.env` 已被 `.gitignore` 忽略（不入库），且按**进程当前工作目录**读取，需从仓库根目录启动服务。
优先级：进程环境变量 > `.env` > 下表默认值；生产部署务必设
`SUITCASE_DEBUG_PAGE_ENABLED=false`。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SUITCASE_BACKEND` | `auto` | `auto` / `ultralytics` / `onnx` / `mock` |
| `SUITCASE_MODEL_PATH` | 空 | 显式指定权重；空则自动发现 |
| `SUITCASE_MODEL_VERSION` | 空 | 覆盖版本名；空则取 meta.json / 目录名 |
| `SUITCASE_DEVICE` | `auto` | `cpu` / `cuda` / `cuda:0` |
| `SUITCASE_CONF_THRESHOLD` | `0.25` | 置信度阈值（不同业务用途可分开配置） |
| `SUITCASE_IOU_THRESHOLD` | `0.7` | NMS IoU 阈值 |
| `SUITCASE_INFERENCE_IMAGE_SIZE` | `1280` | 推理分辨率（V1.2 4.4：1280 起步） |
| `SUITCASE_INFERENCE_CONCURRENCY` | `2` | 同时推理图片数上限（V1.2 7.4 信号量，GPU 建议 1~2） |
| `SUITCASE_WARMUP_ENABLED` | `true` | 启动期推理预热（dummy 图跑 2 次完整 detect），把 ORT/torch 首跑一次性成本挪到启动期，首请求不再显著偏慢；关闭后首请求会慢 |
| `SUITCASE_ASSOCIATE` | `false` | 部件-箱体几何关联（V1.2 4.5，默认关闭=第一版语义） |
| `SUITCASE_TWO_STAGE` | `false` | 两阶段裁剪检测（V1.3 4.4：一阶段大目标、二阶段按箱体裁剪放大检小目标，职责解耦） |
| `SUITCASE_CROP_PAD_RATIO` | `0.15` | 两阶段裁剪时主体框外扩比例（V1.3 4.4：10%~20%） |
| `SUITCASE_HARD_EXAMPLE_CAPTURE` | `true` | 难例触发捕获落盘（V1.2 5.5 一期） |
| `SUITCASE_HARD_EXAMPLE_DIR` | `data/hard_examples` | 难例库目录 |
| `SUITCASE_CLASSES_FILE` | `configs/classes.yaml` | 统一类别体系配置路径（V1.7 共 15 类：6 部件/载体 + 9 整箱/包裹标签） |
| `SUITCASE_MAX_UPLOAD_MB` | `20` | 单图大小上限 |
| `SUITCASE_MAX_IMAGE_LONG_SIDE` | `6000` | 长边上限；超出按 `SUITCASE_DOWNSCALE_OVERSIZE` 压缩或拒绝 |
| `SUITCASE_MAX_IMAGE_PIXELS` | `80000000` | 解码前像素总数上限（内存防护，超限直接 413；纯色 PNG 可用小体积声明巨大尺寸） |
| `SUITCASE_DOWNSCALE_OVERSIZE` | `true` | 超长边时压缩（false 则 413 拒绝） |
| `SUITCASE_MIN_IMAGE_LONG_SIDE` | `1280` | 长边建议下限，仅告警不拒绝（设计文档 7.2） |
| `SUITCASE_BATCH_MAX_IMAGES` | `100` | 单次批量上限 |
| `SUITCASE_BATCH_MAX_REQUEST_MB` | `50` | 批量请求体上限（V1.3 7.2：网关兜底的应用层校验，防误用文件直传） |
| `SUITCASE_BATCH_LOCAL_DIR` | 空 | 批量/路径识别接口允许引用的本地目录白名单（V1.3 7.1）；空 = 禁止本地路径引用（防任意文件读取） |
| `SUITCASE_BATCH_FETCH_TIMEOUT_SECONDS` | `30` | Worker 拉取单张图片（http 引用）的超时 |
| `SUITCASE_BATCH_URL_ALLOW_PRIVATE_IP` | `true` | 批量/路径识别接口 http 引用允许环回/私网地址（内网对象存储用法）；链路本地/云元数据/组播/保留地址无论开关一律拒绝，重定向每跳同样检查；生产建议 `false` |
| `SUITCASE_BATCH_MAX_ACTIVE_JOBS` | `4` | 并发批量任务上限（超出 429） |
| `SUITCASE_JOB_TTL_SECONDS` | `86400` | 批量任务结果保留时长（V1.2 7.4：24 小时） |
| `SUITCASE_BATCH_STATE_DIR` | `data/batch_jobs` | 批量任务状态落盘目录（重启恢复用） |
| `SUITCASE_DEBUG_PAGE_ENABLED` | `true` | 调试台开关（`/debug` 与 `/api/v1/debug/*`）；生产环境设 `false` |
| `SUITCASE_DEBUG_ALLOW_REMOTE` | `false` | 调试台本机限制的放行开关：默认仅回环客户端可访问（远程 403，代理透传的 `X-Forwarded-For` 同样检查）；确需远程才开 |
| `SUITCASE_DEBUG_DATASET_DIR` | 空 | 调试页数据集根目录；空 = 用 `configs/train.yaml` 的 `dataset.root` |
| `SUITCASE_DEBUG_JOB_DIR` | `data/debug_jobs` | 调试台脚本任务日志落盘目录 |
| `SUITCASE_DEBUG_MAX_RUNNING_JOBS` | `1` | 同时运行的训练/评估/导出任务上限 |
| `SUITCASE_LOG_LEVEL` | `INFO` | 日志级别 |

## 部件-箱体关联（V1.2 4.5，默认关闭）

开启 `SUITCASE_ASSOCIATE=true` 后，检测结果按几何规则填充 `suitcase_id`：
仅置信度 ≥ 0.5 的 `suitcase_body` 参与关联并按 x 从左到右编号 1~N；部件按
中心点包含、交集 IoU、离散兜底三级规则归属；无法裁决输出 `-1`。
`luggage_tray` 是容器/独立物（V1.6 4.5：即使托盘包住箱体也不会被判给箱体），
V1.7 并入的 9 类整箱/包裹标签（含直接合并复用的 `backpack`）同样是整体描述而非部件——
它们都**不参与部件归属**，固定输出 `-1`。关闭时恒为 `0`（第一版默认语义），接口无破坏性变更。

## 两阶段裁剪检测（V1.3 4.4，默认关闭）

开启 `SUITCASE_TWO_STAGE=true` 后，推理包装为两阶段模式（`two-stage(<backend>)`）：
一阶段全图推理**只保留大目标**（`suitcase_body`、`telescopic_handle`、
`fixed_handle`、`luggage_tray` 及 V1.7 的 9 类整箱/包裹标签（含 `backpack`）——类别表中
`stage: 1` 的 13 个条目）；按 `suitcase_body` 框外扩 `SUITCASE_CROP_PAD_RATIO`
（10%~20%）裁剪放大后二阶段推理，**只保留小目标**（`suitcase_wheel`、`luggage_tag`——
`stage: 2` 的条目），坐标按裁剪偏移逆映射回原图，合并后做同类 NMS 去重（跨裁剪重叠
区域的重复检出）。行李框与整箱/包裹标签虽属大目标，但**不作为裁剪源**
（它们不带轮子/标签等小目标），避免生成无效裁剪区。两阶段类别集合不相交（职责解耦），
因此不会出现同一目标被两阶段重复检出。注意两阶段模式的端到端耗时随裁剪框数量线性
增长（V1.3 7.2：P95 延迟目标为单阶段 1,280 分辨率基线）。

## 模型与导出头（YOLO26 双头）

训练与部署使用 **YOLO26**（ultralytics >= 8.4，v8.4.0 起提供），预训练权重
`yolo26n.pt`（基线）、`yolo26m.pt` 与 `yolo26l.pt`（规模对照）已随仓库内置在根目录
（其他规模的下载地址、国内镜像与校验方式见
[docs/训练指南.md 1.3](docs/训练指南.md)）。相对上一代，它移除了 DFL、内置 ProgLoss + STAL 小目标感知标签分配
（对 `suitcase_wheel`、`luggage_tag` 等 stage 2 小目标更友好），并提供原生
端到端推理。

YOLO26 是双检测头架构：one-to-many 与 one-to-one 两个头**训练时都会训练**，因此
换导出头不需要重训，只影响部署形态。

| 导出头 | 输出形状 | 后处理 | 适用 |
| --- | --- | --- | --- |
| `one-to-many`（默认） | `(N, 4+nc, 8400)` | 需 NMS | 精度略高；服务端解码与 YOLOv8 完全一致 |
| `end-to-end` | `(N, 300, 6)` = `[x1, y1, x2, y2, conf, cls]` | 无需 NMS | 延迟更稳、CPU 更快；每图硬上限 300 个检测 |

切换方式：改 `configs/train.yaml` 的 `export.head`，或导出时用 `--head end-to-end`
临时覆盖。`export_model.py` 会把导出头写进 `meta.json` 的 `onnx.head` 并校验输出
形状；服务端 `OnnxDetector` 以 ONNX 图的实际输出形状为主判据（`meta.json` 只做核对，
冲突时告警并以形状为准，防止手改权重后 meta 过期导致静默错解），两种布局都能解码
（端到端分支跳过 NMS，只做阈值过滤、坐标还原与类别越界丢弃）。

两点注意：

- 端到端头每图最多 300 个检测。两阶段裁剪模式下二阶段小目标密集时可能触及上限，
  服务端在饱和时会打 warning；精度敏感场景优先用 `one-to-many`。
- YOLO26 与 YOLOv8 权重结构不兼容，**不能互相加载**，换系列必须重训；YOLOv8 也没有
  `nms` 导出开关，`--head end-to-end` 仅对双头模型有效。

## 难例回流（V1.2 5.5，一期：捕获 + 落盘）

推理服务内置难例触发捕获：置信度落在 [0.30, 0.50) 的边缘样本
（窗口下限随 `SUITCASE_CONF_THRESHOLD` 自适应：不低于推理阈值，
阈值 ≥ 0.50 时停用该触发器）、
`fixed_handle` 与 `telescopic_handle` 框 IoU > 0.8、单个箱体内轮子数 > 8 等
结构冲突。命中的原图与检测元数据（request_id、触发原因与涉及类别）按
「触发原因 / 涉及类别」两级分桶写入难例库 `data/hard_examples/`，供人工
抽样复核与增量训练（二期机制）。落盘失败仅记日志，不影响接口响应；含
个人信息的样本入库前应按设计文档 5.4 处理。

## 测试

```bash
python -m pytest tests/ -q
```

覆盖：图片校验（413/415/422、EXIF 方向、超长边压缩、解码前像素总数上限、
极端长宽比兜底）、letterbox 坐标还原
（往返一致性）、NMS、mock 检测器确定性、ONNX 后处理（手工构造 ONNX 模型端到端
验证坐标/置信度/NMS、通道按 meta 类别表名称映射）、权重发现优先级与后端/
权重后缀不匹配的可操作报错、两阶段裁剪检测（V1.3 4.4：职责解耦过滤、坐标逆映射、
跨裁剪同类去重、mock 包装端到端）、部件-箱体关联规则（V1.2 4.5 各裁决分支、
luggage_tray / 9 类整箱标签（含合并复用的 backpack）不参与归属）、标签分类并入检测类别表
（15 类口径、`classes.yaml` 校验与 `/label-categories` 查询、推理输出新标签类）、
难例触发捕获与两级分桶落盘（窗口随
推理阈值自适应）、批量引用拉取（白名单内本地路径/file://、越界与
逃逸拒绝、大小超限、http 下载失败、SSRF 地址策略/重定向校验/IPv4-mapped
防绕过、有界读取）、单图/批量请求体 Content-Length 预检与 chunked 有界读取、
API 单图（multipart 与 Base64 两种上传）
与批量全流程（URL/路径 JSON 提交、请求体 413 兜底、逐图错误码、
PARTIAL_SUCCESS、request_id 透传与任务审计关联、并发 429、状态机大写枚举、重启后未完成
任务置 FAILED）、脚本层（权重发现不被 ONNX 劫持、批次分组划分与新增图片告警、
重训旧产物清理、评估前类别口径校验、导出数值比对匹配逻辑）、
调试台（页面自包含、数据集路径越界拒绝、参数覆盖不影响主检测器、
检测器缓存命中、脚本任务启动/日志 cursor/停止进程树/并发上限、
仅本机访问限制）。

## Docker 部署（生产推荐）

仓库根目录提供三件套：`Dockerfile`（CPU + ONNX 生产镜像）、`.dockerignore`、
`docker-compose.yml`（单机单实例编排）。需要 NVIDIA GPU 加速时另可选
`Dockerfile.gpu` + `docker-compose.gpu.yml` 覆盖层（见下文「GPU 部署（可选）」，
默认 CPU 部署不变）。

镜像设计约束（与下方「部署要点」一致）：

- 只打包推理运行所需（`app/` + `configs/`）：训练脚本、数据集、权重不入镜像，
  权重在运行时以只读卷挂载——先把 `models/<版本>/weights/model.onnx` 与
  `models/<版本>/meta.json` 放到宿主机 `models/` 下；
- **单 worker 硬约束**：批量任务状态存进程内存，镜像固定 `--workers 1`，
  多实例需先引入共享存储；
- 调试台在镜像层默认关闭（`SUITCASE_DEBUG_PAGE_ENABLED=false`）：镜像 ENV 属
  进程环境变量、优先级高于挂载的 `.env` 文件，确需开启用 compose
  `environment:` 覆盖；
- onnxruntime 依赖的 `libgomp1` 已在镜像内安装；国内网络构建时换 pip 源：
  `docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`
  后再 `docker compose up -d`（`docker compose up` 不接受 `--build-arg`）。也可先设
  环境变量 `PIP_INDEX_URL` 再 `docker compose up -d --build`，`build.args` 会自动读取。

```bash
# 1. 准备配置与模型
cp .env.example .env      # 按需修改；compose 启动时整份注入进程环境变量

# 2. 构建并启动
docker compose up -d --build

# 3. 验证
curl http://127.0.0.1:8000/api/v1/health
curl http://127.0.0.1:8000/api/v1/model/info

# 4. 日志与停止
docker compose logs -f suitcase-api
docker compose down       # 加 -v 会连命名卷一起删（批量任务状态/难例库）
```

`docker-compose.yml` 关键配置：`models/` 只读挂载、`data/` 用命名卷
`suitcase-data` 持久化（批量任务状态与难例库）、`.env` 可选注入
（compose >= 2.24，不存在则用镜像默认值，无权重时回退 mock）、健康检查走
`/api/v1/health`。容器加固：根文件系统 `read_only`（应用唯一写入点 `/app/data`，
`/tmp` 挂 tmpfs）、`cap_drop: ALL`、`no-new-privileges`、json-file 日志轮转
（单文件 10 MB × 3）。换模型：替换宿主机 `models/<版本>/` 文件后
`docker compose restart`（检测器在启动时加载并预热，auto 后端按 mtime 取最新）。

### GPU 部署（可选）

默认镜像是 CPU + ONNX Runtime；需要 NVIDIA GPU 加速时，叠加 `Dockerfile.gpu` +
`docker-compose.gpu.yml` 覆盖层（不改动默认 CPU 编排）：

```bash
# 1. 宿主机验证 GPU 直通（需 NVIDIA 驱动 + NVIDIA Container Toolkit；
#    Windows 需 Docker Desktop WSL2 后端 + GPU 支持，macOS 不支持）
docker run --rm --gpus all nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04 nvidia-smi

# 2. 构建并启动 GPU 编排（独立镜像标签 suitcase-api:gpu）
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build

# 3. 验证实际执行设备：device 应为 cuda（回退 CPU 时如实上报 cpu）
curl http://127.0.0.1:8000/api/v1/model/info
```

- GPU 镜像基于 `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04`（CUDA 12.8 + cuDNN 9，
  Ubuntu 24.04 自带 Python 3.12），用独立 venv 安装 `onnxruntime-gpu==1.26.0`
  （ONNX Runtime 官方兼容矩阵中 1.26.x 对应 CUDA 12.8 + cuDNN 9）；其余设计
  （只打包 `app/` + `configs/`、非 root、只读根文件系统、健康检查、单 worker）
  与 CPU 镜像一致。
- 覆盖层设置 `SUITCASE_DEVICE=cuda`（优先级高于 `.env`）并预留 NVIDIA GPU 设备
  （`deploy.resources.reservations.devices`）；若 `CUDAExecutionProvider` 不可用，
  应用会告警并回退 CPU，`/api/v1/model/info` 的 `device` 字段如实上报实际设备。
- 宿主机驱动需支持 CUDA 12.8；`.env` 生产组合（`SUITCASE_BACKEND=onnx` 等）与
  CPU 部署相同；国内 pip 源用法同 CPU（`build --build-arg PIP_INDEX_URL=...` 再 `up -d`）。
- 切换 CPU / GPU 前先 `docker compose down`（`container_name` 固定为 `suitcase-api`）；
  升级 CUDA / cuDNN / onnxruntime-gpu 时三者需版本配套，见 ONNX Runtime CUDA EP 兼容矩阵。

## 打包为可执行文件（PyInstaller）

没有 Docker 的 Windows / 内网机器上，可用仓库根目录的 `suitcase-api.spec` 把推理服务
打成免装 Python 的单目录可执行程序。打包口径与 Docker 镜像一致：**只含 CPU 推理**
（`onnx` / `mock` 后端），`torch` / `ultralytics` 等训练栈由 spec 显式排除；
`configs/classes.yaml`、`configs/train.yaml` 与 `app/static/debug.html` 作为内置资源随包分发。
PyInstaller 不支持跨系统交叉编译，需在目标操作系统上构建（Windows 出 `.exe`）。

```bash
# 1. 安装打包依赖（推理依赖 + PyInstaller）
python -m pip install -r requirements-build.txt

# 2. 在仓库根目录构建（产物目录：dist/suitcase-api/）
python -m PyInstaller --noconfirm --clean suitcase-api.spec
```

产物为 onedir 单目录（Windows 下入口是 `suitcase-api.exe`，Linux/macOS 为同名可执行文件）：

```text
dist/suitcase-api/
├── suitcase-api.exe        # 可执行入口，等价于 python -m app
└── _internal/              # Python 运行库、onnxruntime DLL 与内置资源（勿改名/删除）
```

运行时把 `.env`、`models/<版本>/weights/model.onnx`、`models/<版本>/meta.json`
（以及可选的 `configs/` 覆盖文件）放到**可执行文件同级目录**，结构与仓库一致：

```bash
cd dist/suitcase-api
./suitcase-api.exe --host 127.0.0.1 --port 8000
# 源码环境等价入口：python -m app --host 127.0.0.1 --port 8000
```

- 默认仍绑 `127.0.0.1:8000`；`--host 0.0.0.0` 才对局域网开放。只接受 `--host` / `--port` /
  `--log-level`，其余配置走 `SUITCASE_*` 环境变量；固定单 worker（同 Docker 约束）。
- 冻结后运行期相对路径先看当前工作目录（已存在时优先），否则回退到**可执行文件所在目录**（部署根）：
  `models/` 自动发现、`data/` 下的难例库与批量任务状态、`SUITCASE_*` 相对路径都按此解析
  （显式绝对路径照常生效）；随包内置的 `configs/` 从 `_internal/` 兜底读取，exe 同级 `configs/`
  同名文件可覆盖。无权重时回退 mock。
- `.env` 仍按**当前工作目录**读取（与源码运行一致），建议在可执行文件所在目录启动。
- 打包版不含 `scripts/` 与训练依赖：调试台的「训练 / 评估 / 导出」任务会被明确拒绝（400），
  其余推理与数据集功能可用；生产环境同样设 `SUITCASE_DEBUG_PAGE_ENABLED=false`。
- 未使用 `--onefile`：onnxruntime 原生 DLL 每次启动解压到临时目录会拖慢冷启动，且更易被杀软拦截；
  分发时整体拷贝 `dist/suitcase-api/` 目录即可。

## 部署要点（对应设计文档第 8 节）

- 开发/基线：NVIDIA GPU + PyTorch（`SUITCASE_BACKEND=ultralytics`）
- 生产 CPU：导出 ONNX 后 `SUITCASE_BACKEND=onnx`（自定义 letterbox/NMS/坐标
  还原已与 ultralytics 原生实现对齐验证）；YOLO26 端到端头可省去 NMS，
  CPU 上推理更快、延迟更稳（见上文「模型与导出头」一节）
- 并发防护（V1.2 7.4）：全局推理信号量限制同时推理图片数，防并发大图
  解码/推理造成内存/显存峰值；单图接口在线程池执行解码与推理
- 批量任务状态机（V1.3 7.4）：`PENDING -> PROCESSING -> SUCCESS |
  PARTIAL_SUCCESS | FAILED`。批量接口仅接收图片 URL / 内网路径引用，
  Worker 异步拉取解码（请求体应用层兜底 ≤ 50 MB）；个别图片失败（400
  引用无效 / 413 超限 / 415 格式 / 422 解码）不整体置 FAILED——已成功
  图片的推理结果保留，任务进入 PARTIAL_SUCCESS，`summary` 区分
  `succeeded_count` / `failed_count` 且每张失败图片带独立错误码
  `error_code`，调用方仅重提失败子集；任务状态落盘到 `data/batch_jobs/`，
  服务重启后未完成任务统一置为 `FAILED`（原因：服务重启），已结束任务
  保留 24 小时后自动清理
- 高吞吐低延迟：后续可按设计文档引入动态批处理、TensorRT 或任务队列
- **单 worker 运行**：批量任务状态存于进程内存，`uvicorn --workers N` 下提交与轮询
  命中不同 worker 会 404；多实例部署需先引入 Redis 等共享存储（设计文档 7.4
  的任务队列阶段）
- 批量 URL 拉取带 SSRF 防护：目标地址在下载前做策略检查（链路本地/云元数据/
  组播/保留地址一律拒绝），重定向每一跳同样校验；环回与私网默认放行
  （内网对象存储用法），生产收紧设 `SUITCASE_BATCH_URL_ALLOW_PRIVATE_IP=false`
- 调试台双重防线：`SUITCASE_DEBUG_PAGE_ENABLED=false` 之外，调试接口默认仅允许
  本机（回环）访问，远程客户端 403；反向代理透传的 `X-Forwarded-For` 含远程
  地址时同样拒绝，确需远程才设 `SUITCASE_DEBUG_ALLOW_REMOTE=true`
- POC 阶段无鉴权，生产化前需增加 API Key / 网关（设计文档 7.2）

## 数据合规提醒（设计文档 5.4）

真实场景图片可能含人脸、行李牌个人信息，入库前需做脱敏并限制访问范围；
训练数据优先自采与业务系统图片，第三方素材需确认授权。
