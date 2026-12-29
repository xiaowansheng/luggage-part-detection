# 行李箱部件识别服务 · API 文档

> 本文档依据当前代码实现整理（2026-12-29），覆盖全部对外业务接口与本地调试台接口。
> 在线文档（服务启动后）：Swagger UI `http://127.0.0.1:8000/docs`、ReDoc `http://127.0.0.1:8000/redoc`、OpenAPI JSON `http://127.0.0.1:8000/openapi.json`。
> 接口设计基线见 [设计文档.md](设计文档.md) 第 7 节；环境变量完整清单见仓库根目录 `.env.example` 与 [README.md](../README.md)。

## 1. 通用约定

### 1.1 服务地址与协议

- 默认监听：`http://127.0.0.1:8000`（启动命令：`python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`，或 `python -m app`）
- 除文件上传（`multipart/form-data`）与图片/日志下载外，请求与响应均为 UTF-8 JSON
- 接口无鉴权，生产部署需置于内网 / 网关之后
- 接口使用统一响应外壳：

```json
{
  "code": 0,
  "message": "success",
  "data": {}
}
```

- 成功时 `code = 0`、`message = "success"`，HTTP 状态码通常为 `200`（批量提交与调试任务提交为 `202`）
- 失败时 `data = null`，`code` 与 HTTP 状态码数值一致，`message` 为可直接展示的原因：

```json
{
  "code": 400,
  "message": "图片文件不存在: nope.jpg",
  "data": null
}
```

> 例外：框架级路由错误（如路径不存在 404、方法不允许 405，含调试台关闭后访问 `/debug`、`/api/v1/debug/*`）返回 FastAPI 默认的 `{"detail": "..."}`，不含上述统一外壳。

### 1.2 请求追踪（X-Request-ID）

- 请求头可携带 `X-Request-ID`，服务端原样透传并在响应头回显；未携带时服务端生成（形如 `req-xxxxxxxxxxxx`）
- 单图推理与批量任务的 `data.request_id` 与响应头 `X-Request-ID` 为同一值，用于全链路排查

### 1.3 错误码

| HTTP / code | 含义 |
| --- | --- |
| `400` | 请求本身有误：空文件/空路径/空引用、缺少必需字段（业务层）、白名单外本地路径、文件不存在、下载失败、批量数量为 0 或超上限等 |
| `403` | 调试台仅允许本机访问（非回环客户端，或 `X-Forwarded-For` 含远程地址） |
| `404` | 资源不存在：`job_id` 不存在或已过期、调试任务不存在、调试台关闭时的调试路由等 |
| `413` | 超过大小上限：图片超过 `SUITCASE_MAX_UPLOAD_MB`、长边超限且未开启压缩、像素总数超过 `SUITCASE_MAX_IMAGE_PIXELS`、批量请求体超过 `SUITCASE_BATCH_MAX_REQUEST_MB` |
| `415` | 不支持的图片格式（仅 JPEG / PNG） |
| `422` | 请求体/参数校验失败，或图片解码失败（内容损坏/不可解码） |
| `429` | 并发额度超限：批量任务数达到 `SUITCASE_BATCH_MAX_ACTIVE_JOBS`，或调试脚本任务数达到 `SUITCASE_DEBUG_MAX_RUNNING_JOBS` |
| `500` | 服务内部错误（不向客户端泄露内部细节，具体堆栈见服务端日志） |

### 1.4 输入图片规格（业务接口通用）

| 项目 | 规则 | 相关配置 |
| --- | --- | --- |
| 格式 | JPEG、PNG；其他格式 415 | — |
| 单张大小 | 默认 ≤ 20 MB，超出 413 | `SUITCASE_MAX_UPLOAD_MB` |
| 长边上限 | 默认 6000 px；超出默认压缩（`true`），设 `false` 则 413 | `SUITCASE_MAX_IMAGE_LONG_SIDE`、`SUITCASE_DOWNSCALE_OVERSIZE` |
| 像素总数 | 默认 ≤ 8000 万，解码前拦截并返回 413 | `SUITCASE_MAX_IMAGE_PIXELS` |
| 长边建议下限 | 默认 1280 px，低于时仅写入 `warnings` 告警不拒绝 | `SUITCASE_MIN_IMAGE_LONG_SIDE` |

### 1.5 调试台开关

- `SUITCASE_DEBUG_PAGE_ENABLED`（默认 `true`）：设为 `false` 后 `/debug` 与 `/api/v1/debug/*` 路由完全不注册（访问 404），业务接口不受影响
- 调试接口默认仅允许本机回环访问（远程 403）；确需远程使用设 `SUITCASE_DEBUG_ALLOW_REMOTE=true`
- Swagger/ReDoc/OpenAPI 文档端点不受该开关控制，关闭调试台后仍可访问

---

## 2. 接口总览

### 业务接口（始终注册）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/api/v1/detect` | 单图识别（multipart 文件流或 JSON Base64），同步返回 |
| `POST` | `/api/v1/detect/path` | 单图路径识别（JSON 传入图片路径 / URL，不传文件），同步返回 |
| `POST` | `/api/v1/detect/batch` | 批量识别提交（URL / 路径列表，异步），返回 `job_id` |
| `GET` | `/api/v1/detect/batch/{job_id}` | 查询批量任务状态与结果 |
| `GET` | `/api/v1/health` | 健康检查 |
| `GET` | `/api/v1/model/info` | 模型版本、类别表与运行配置 |
| `GET` | `/api/v1/label-categories` | 整箱/包裹 9 类标签分类视图 |

### 调试台接口（`SUITCASE_DEBUG_PAGE_ENABLED=false` 时全部不存在）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/debug` | 单文件调试页（HTML） |
| `GET` | `/api/v1/debug/env` | 环境、依赖、GPU、数据集、模型与配置快照 |
| `GET` | `/api/v1/debug/dataset/images` | 分页列数据集图片 |
| `GET` | `/api/v1/debug/dataset/image` | 按相对路径返回数据集图片二进制 |
| `GET` | `/api/v1/debug/dataset/label` | 返回图片对应的 YOLO 标注框（GT） |
| `POST` | `/api/v1/debug/infer` | 带参数覆盖的调试推理 |
| `POST` | `/api/v1/debug/detectors/reload` | 清空调试检测器缓存，重新发现模型 |
| `GET` | `/api/v1/debug/tasks` | 脚本任务列表（训练/评估/导出） |
| `POST` | `/api/v1/debug/tasks` | 启动脚本任务（202） |
| `GET` | `/api/v1/debug/tasks/{job_id}` | 任务状态与增量日志 |
| `POST` | `/api/v1/debug/tasks/{job_id}/stop` | 停止任务（结束整棵进程树） |
| `GET` | `/api/v1/debug/tasks/{job_id}/log` | 下载任务完整日志（text/plain） |

---

## 3. 业务接口

### 3.1 单图识别 `POST /api/v1/detect`

按 `Content-Type` 接收两种上传方式之一，同步返回识别结果。

**请求参数（Query）**

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `visualize` | bool | `false` | 是否返回检测标注图（`data.visualization_base64`，PNG 的 base64） |

**请求体方式 A：`multipart/form-data`**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `file` | file | 是 | 图片文件（JPEG / PNG） |

- 必须携带合法的 `Content-Length`，不支持 chunked 传输（缺失或带 `Transfer-Encoding` 返回 400）
- 空文件 400，超过大小上限 413

**请求体方式 B：`application/json`（Base64）**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `image_base64` | string | 是 | 图片内容的 base64 编码（不含 `data:` 前缀） |
| `filename` | string | 否 | 可选文件名，仅用于日志与错误提示 |

- base64 非法 422；解码后为空 400；解码后超过大小上限 413

**请求示例**

```bash
# multipart 文件流
curl -X POST "http://127.0.0.1:8000/api/v1/detect?visualize=true" \
     -H "X-Request-ID: req-demo-001" -F "file=@suitcase.jpg"

# JSON Base64
curl -X POST "http://127.0.0.1:8000/api/v1/detect" \
     -H "Content-Type: application/json" \
     -d '{"image_base64": "'$(base64 -w0 suitcase.jpg)'", "filename": "suitcase.jpg"}'
```

**响应 `data`（`DetectData`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `request_id` | string | 请求追踪 id：透传 `X-Request-ID` 或服务端生成 |
| `image_id` | string | 本次推理的图片唯一 id（`img-xxxxxx`） |
| `image_width` | int | 原图宽（像素，以服务端实际加载为准） |
| `image_height` | int | 原图高（像素） |
| `model_version` | string | 模型版本号 |
| `detections` | array | 检测框列表，按置信度降序，元素为 `Detection`（见下表） |
| `inference_time_ms` | float | 纯模型推理耗时（仅模型前向，不含前后处理） |
| `total_time_ms` | float | 服务端处理段耗时：校验、解码、预处理、推理、后处理、结果构建与可视化（如请求）；不含请求体读取/Base64 解码、响应校验与序列化、难例落盘 |
| `warnings` | string[] | 输入规格类告警（非错误，如分辨率偏低） |
| `visualization_base64` | string \| null | `visualize=true` 时为标注图 PNG 的 base64（零检测时也返回原图），否则 `null` |

**`Detection` 字段**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `suitcase_id` | int | 归属行李箱实例：`0` = 未启用关联（`SUITCASE_ASSOCIATE=false`）；`-1` = 无法判定，或 `luggage_tray` / 9 类整箱·包裹标签等不参与关联的类别；`1~N` = 按 x 从左到右排序的第 N 个 `suitcase_body` 实例 |
| `class_id` | int | 类别 ID，对应 `configs/classes.yaml` |
| `class_name` | string | 类别英文名 |
| `confidence` | float | 置信度（0~1） |
| `bbox` | float[4] | `[x1, y1, x2, y2]`，原图像素坐标，左上角为原点 |

**响应示例**

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "request_id": "req-demo-001",
    "image_id": "img-36ef83",
    "image_width": 640,
    "image_height": 480,
    "model_version": "suitcase-parts-v1",
    "detections": [
      {
        "suitcase_id": 1,
        "class_id": 0,
        "class_name": "suitcase_body",
        "confidence": 0.9522,
        "bbox": [163.6, 67.8, 469.2, 389.8]
      },
      {
        "suitcase_id": 1,
        "class_id": 1,
        "class_name": "telescopic_handle",
        "confidence": 0.9436,
        "bbox": [300.4, 9.6, 332.4, 125.4]
      }
    ],
    "inference_time_ms": 2.37,
    "total_time_ms": 3.0,
    "warnings": [
      "图片长边 640px 低于建议值 1280px，小尺寸部件检出不可靠"
    ],
    "visualization_base64": null
  }
}
```

**常见错误**

| 场景 | 状态码 |
| --- | --- |
| 缺少 `file` 字段 / 缺少 `image_base64` 字段 | 422 |
| 空文件 / `image_base64` 解码后为空 | 400 |
| base64 非法 / 图片内容损坏不可解码 | 422 |
| 非 JPEG / PNG | 415 |
| 空 POST 请求（无任何字段） | 422 |

---

### 3.2 路径识别 `POST /api/v1/detect/path`

接收服务端可访问的图片路径 / URL（JSON），拉取图片后同步返回识别结果，**不传图片文件**。响应 `data` 与 `/api/v1/detect` 完全一致（`DetectData`，含 `visualize` 行为）。

**请求参数（Query）**

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `visualize` | bool | `false` | 是否返回检测标注图（base64 PNG） |

**请求体（`application/json`，`DetectPathRequest`）**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `image_path` | string | 是 | 图片路径：`http(s)` URL，或 `SUITCASE_BATCH_LOCAL_DIR` 白名单目录内的本地路径（支持绝对路径、相对白名单根的相对路径、`file://` URL） |

**图片引用安全策略（与批量接口共用 `app/services/fetcher.py`）**

- `http://` / `https://`：流式下载，超过单图大小上限即中止并返回 413；下载前对目标主机 DNS 解析出的全部 IP 做地址策略检查，重定向每一跳同样检查
  - 链路本地（含云元数据 `169.254.169.254`）/ 组播 / 保留地址无论开关一律拒绝
  - 环回与私网地址默认放行（内网对象存储用法）；生产可设 `SUITCASE_BATCH_URL_ALLOW_PRIVATE_IP=false` 收紧
- 本地路径 / `file://`：必须在 `SUITCASE_BATCH_LOCAL_DIR` 白名单目录内；白名单为空时**禁止一切本地路径引用**；相对路径按白名单根目录解析，`../` 逃逸与符号链接逃逸均被拒绝
- 下载超时：`SUITCASE_BATCH_FETCH_TIMEOUT_SECONDS`（默认 30 秒）

**请求示例**

```bash
# 本地路径（须在 SUITCASE_BATCH_LOCAL_DIR 白名单目录内）
curl -X POST "http://127.0.0.1:8000/api/v1/detect/path?visualize=true" \
     -H "Content-Type: application/json" \
     -d '{"image_path": "datasets/images/batch01_img0001.jpg"}'

# http(s) URL
curl -X POST "http://127.0.0.1:8000/api/v1/detect/path" \
     -H "Content-Type: application/json" \
     -d '{"image_path": "http://storage.local/imgs/001.jpg"}'
```

**常见错误**

| 场景 | 状态码 |
| --- | --- |
| `image_path` 为空 / 纯空白 | 400 |
| 未配置 `SUITCASE_BATCH_LOCAL_DIR` 而传本地路径 | 400 |
| 本地路径不在白名单目录内 / 文件不存在 / 下载失败 / 目标地址不允许 | 400 |
| 图片超过大小上限 | 413 |
| 图片格式非 JPEG / PNG | 415 |
| 图片解码失败 / 请求体校验失败（缺字段、类型错误） | 422 |

---

### 3.3 批量识别提交 `POST /api/v1/detect/batch`

接收图片引用列表（URL / 白名单本地路径），创建异步任务并立即返回 `job_id`，不接收文件直传。

**请求体（`application/json`，`BatchSubmitRequest`）**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `images` | string[] | 是 | 图片引用列表：对象存储 URL（http/https）或 `SUITCASE_BATCH_LOCAL_DIR` 白名单内的本地路径；单次 1~`SUITCASE_BATCH_MAX_IMAGES`（默认 100）张 |

- 请求体大小上限：`SUITCASE_BATCH_MAX_REQUEST_MB`（默认 50 MB），超限 413
- 引用可达性、白名单与 SSRF 校验在 Worker 逐张拉取阶段判定，单张失败不影响整批

**请求示例**

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/detect/batch" \
     -H "Content-Type: application/json" \
     -d '{"images": ["http://storage.local/imgs/001.jpg", "/mnt/share/imgs/002.jpg"]}'
```

**响应（HTTP 202，`BatchSubmitData`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `job_id` | string | 任务唯一 id（`job-` + 16 位 hex） |
| `status` | string | 提交瞬间状态，恒为 `PENDING` |
| `accepted` | int | 受理的图片数量 |
| `poll_url` | string | 轮询地址 `/api/v1/detect/batch/{job_id}` |

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "job_id": "job-a1b2c3d4e5f60718",
    "status": "PENDING",
    "accepted": 2,
    "poll_url": "/api/v1/detect/batch/job-a1b2c3d4e5f60718"
  }
}
```

**常见错误**

| 场景 | 状态码 |
| --- | --- |
| 请求体超过大小上限 | 413 |
| 请求体校验失败（非 JSON、缺 `images`、元素非字符串） | 422 |
| `images` 为空或超过单次数量上限 | 400 |
| 并发任务数达到 `SUITCASE_BATCH_MAX_ACTIVE_JOBS`（默认 4） | 429 |

---

### 3.4 查询批量任务 `GET /api/v1/detect/batch/{job_id}`

**路径参数**

| 参数 | 说明 |
| --- | --- |
| `job_id` | 批量任务 id |

**任务状态机**

```text
PENDING -> PROCESSING -> SUCCESS | PARTIAL_SUCCESS | FAILED
```

| 状态 | 含义 |
| --- | --- |
| `PENDING` | 已受理，Worker 尚未开始 |
| `PROCESSING` | 正在逐图拉取/推理 |
| `SUCCESS` | 全部图片处理成功 |
| `PARTIAL_SUCCESS` | 部分图片失败，已成功图片结果保留 |
| `FAILED` | 任务级失败（服务重启、运行器崩溃等），`error` 字段给原因 |

**响应 `data`（`BatchJobData`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `job_id` | string | 任务 id |
| `status` | string | 任务状态（见上表） |
| `request_id` | string \| null | 提交请求的 `request_id`（审计关联） |
| `accepted` | int | 受理图片数 |
| `progress` | object | `{total, processed, succeeded, failed}` |
| `summary` | object \| null | 任务结束后为 `{succeeded_count, failed_count}`，进行中为 `null` |
| `created_at` | float | 创建时间戳（Unix 秒） |
| `updated_at` | float | 最后状态变更时间戳（Unix 秒），TTL 过期清理以此为准 |
| `results` | array \| null | 任务结束后返回逐图结果列表，进行中为 `null` |
| `error` | string \| null | 仅任务级 `FAILED` 时非空（如 `"服务重启"`） |

**逐图结果 `results[]`（`BatchImageResult`）**

结果项按 `status` 只带对应分组的字段（另一组字段**不出现**，而不是填 `null`）：

| 字段 | 类型 | 出现条件 | 说明 |
| --- | --- | --- | --- |
| `filename` | string | 始终 | 提交时的图片引用（URL / 路径） |
| `status` | string | 始终 | `ok` / `failed` |
| `request_id` | string | 成功 | 该图推理的 `request_id` |
| `image_id` | string | 成功 | 该图唯一 id |
| `image_width` / `image_height` | int | 成功 | 原图宽高（像素） |
| `model_version` | string | 成功 | 模型版本 |
| `detections` | Detection[] | 成功 | 该图检测框（字段同 3.1 `Detection`） |
| `inference_time_ms` | float | 成功 | 纯模型推理耗时（毫秒） |
| `total_time_ms` | float | 成功 | 服务端处理耗时（毫秒） |
| `warnings` | string[] | 成功 | 输入规格告警（可能为空数组） |
| `error` | string | 失败 | 可直接展示的失败原因 |
| `error_code` | int | 失败 | 该图独立错误码：`400` 引用无效/下载失败、`413` 超限、`415` 格式不支持、`422` 解码失败、`500` 内部错误 |

成功项不含 `visualization_base64`（批量结果不带可视化图，控制响应体积）。

**响应示例（PARTIAL_SUCCESS）**

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "job_id": "job-a1b2c3d4e5f60718",
    "status": "PARTIAL_SUCCESS",
    "request_id": "req-batch-001",
    "accepted": 2,
    "progress": {"total": 2, "processed": 2, "succeeded": 1, "failed": 1},
    "summary": {"succeeded_count": 1, "failed_count": 1},
    "created_at": 1798520000.0,
    "updated_at": 1798520001.2,
    "results": [
      {
        "filename": "http://storage.local/imgs/001.jpg",
        "status": "ok",
        "request_id": "req-batch-001",
        "image_id": "img-1a2b3c",
        "image_width": 1920,
        "image_height": 1080,
        "model_version": "suitcase-parts-v1",
        "detections": [
          {
            "suitcase_id": 1,
            "class_id": 0,
            "class_name": "suitcase_body",
            "confidence": 0.93,
            "bbox": [120.0, 80.0, 900.0, 780.0]
          }
        ],
        "inference_time_ms": 25.4,
        "total_time_ms": 38.7,
        "warnings": []
      },
      {
        "filename": "/mnt/share/imgs/002.jpg",
        "status": "failed",
        "error": "图片文件不存在: /mnt/share/imgs/002.jpg",
        "error_code": 400
      }
    ],
    "error": null
  }
}
```

**说明**

- 任务不存在或已过期清理后返回 404
- 任务状态落盘到 `SUITCASE_BATCH_STATE_DIR`（默认 `data/batch_jobs`）；服务重启后未完成的 `PENDING` / `PROCESSING` 任务统一置为 `FAILED`，`error = "服务重启"`，客户端凭 `job_id` 重提
- 已结束任务保留 `SUITCASE_JOB_TTL_SECONDS`（默认 86400 秒 = 24 小时）后自动清理
- 任务状态存于进程内存：仅支持单 worker 运行，多 worker 时提交与轮询命中不同进程会 404

---

### 3.5 健康检查 `GET /api/v1/health`

**响应 `data`（`HealthData`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `status` | string | 恒为 `ok`（服务不可达时调用方拿不到响应） |
| `backend` | string | 实际后端：`ultralytics` / `onnx` / `mock` / `two-stage(...)` |
| `model_version` | string | 当前加载的模型版本 |
| `uptime_seconds` | float | 进程存活时长（秒，保留一位小数） |

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "status": "ok",
    "backend": "mock",
    "model_version": "suitcase-parts-mock-v0",
    "uptime_seconds": 12.3
  }
}
```

---

### 3.6 模型信息 `GET /api/v1/model/info`

**响应 `data`（`ModelInfoData`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `model_version` | string | 模型版本（`meta.json` / 目录名，配置可覆盖） |
| `backend` | string | 实际后端 |
| `device` | string | 推理设备：`cpu` / `cuda` / `cuda:N` / `mock` |
| `inference_image_size` | int | 推理输入分辨率（正方形边长，像素） |
| `conf_threshold` | float | 当前置信度阈值 |
| `iou_threshold` | float | 当前 NMS IoU 阈值 |
| `classes` | array | 类别表（与 `configs/classes.yaml` 一致），元素 `{id, name, cn_name, first_batch, stage}` |
| `class_count` | int | 类别总数（V1.7 为 15） |

- `first_batch`：V1.7 起 15 类全集即标注/训练范围，该字段恒为 `true`（保留兼容）
- `stage`：两阶段职责分层，`1` = 大目标（一阶段全图），`2` = 小目标（二阶段裁剪放大）

**15 类类别表（`classes.yaml`）**

| class_id | name | cn_name | stage |
| --- | --- | --- | --- |
| 0 | suitcase_body | 行李箱主体 | 1 |
| 1 | telescopic_handle | 伸缩拉杆 | 1 |
| 2 | fixed_handle | 固定提手 | 1 |
| 3 | suitcase_wheel | 行李箱轮子 | 2 |
| 4 | luggage_tag | 行李标签 | 2 |
| 5 | luggage_tray | 行李托盘 | 1 |
| 6 | backpack | 背包/双肩包 | 1 |
| 7 | suitcase | 拉杆箱/行李箱 | 1 |
| 8 | duffel_tote | 手提包/旅行袋 | 1 |
| 9 | cardboard_box | 纸箱 | 1 |
| 10 | wrapped_luggage | 塑封/缠膜行李 | 1 |
| 11 | sack_plastic | 编织袋/塑料袋 | 1 |
| 12 | tube_cylinder | 筒状/管状件 | 1 |
| 13 | oversized_special | 异形/超规大件 | 1 |
| 14 | other_unknown | 其他/未知 | 1 |

**响应示例（节选）**

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "model_version": "suitcase-parts-v1",
    "backend": "onnx",
    "device": "cpu",
    "inference_image_size": 1280,
    "conf_threshold": 0.25,
    "iou_threshold": 0.7,
    "classes": [
      {"id": 0, "name": "suitcase_body", "cn_name": "行李箱主体", "first_batch": true, "stage": 1},
      {"id": 3, "name": "suitcase_wheel", "cn_name": "行李箱轮子", "first_batch": true, "stage": 2}
    ],
    "class_count": 15
  }
}
```

---

### 3.7 标签分类视图 `GET /api/v1/label-categories`

返回从 `configs/classes.yaml` 派生的整箱/包裹级 9 类标签分类视图（`class_id` 为 6 及 7~14，`label_id` 为 0~8）。

**响应 `data`（`LabelCategoryListData`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `version` | string | 标签分类视图版本（来自 `classes.yaml`，如 `suitcase-parts-classes-v5`） |
| `count` | int | 标签分类总数（9） |
| `labels` | array | 标签列表（按 `label_id` 升序），元素字段见下表 |

**`labels[]`（`LabelCategoryInfo`）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `class_id` | int | 检测类别 ID（6 及 7~14），与推理结果 `detections[].class_id` 一致 |
| `label_id` | int | 标签分类 ID（0~8，连续编号） |
| `name` | string | 英文标签（唯一键） |
| `cn_name` | string | 中文名称 |
| `visual_basis` | string | 视觉核心依据 |
| `typical_samples` | string[] | 典型正样本 |

**标签映射**

| label_id | class_id | name | cn_name |
| --- | --- | --- | --- |
| 0 | 7 | suitcase | 拉杆箱/行李箱 |
| 1 | 6 | backpack | 背包/双肩包 |
| 2 | 8 | duffel_tote | 手提包/旅行袋 |
| 3 | 9 | cardboard_box | 纸箱 |
| 4 | 10 | wrapped_luggage | 塑封/缠膜行李 |
| 5 | 11 | sack_plastic | 编织袋/塑料袋 |
| 6 | 12 | tube_cylinder | 筒状/管状件 |
| 7 | 13 | oversized_special | 异形/超规大件 |
| 8 | 14 | other_unknown | 其他/未知 |

**响应示例（节选第 1 项）**

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "version": "suitcase-parts-classes-v5",
    "count": 9,
    "labels": [
      {
        "class_id": 7,
        "label_id": 0,
        "name": "suitcase",
        "cn_name": "拉杆箱/行李箱",
        "visual_basis": "规则箱体轮廓 + 轮座/伸缩拉杆（合并硬壳与软壳）",
        "typical_samples": ["PC箱", "铝镁箱", "牛津布登机箱"]
      }
    ]
  }
}
```

---

## 4. 调试台接口

> 仅供本地开发使用，**不属于对外业务契约**，字段可能随开发调整。
> 全部接口默认仅允许本机回环访问（远程 403，`X-Forwarded-For` 含非回环地址同样 403）；`SUITCASE_DEBUG_PAGE_ENABLED=false` 时所有调试路由不注册（404）。错误响应同样使用 `{code, message, data}` 外壳。

### 4.1 调试页 `GET /debug`

返回单文件调试台 HTML（无外部 CDN）。页签包括：推理调试、批量推理、训练·评估·导出、数据集、环境信息。

### 4.2 环境快照 `GET /api/v1/debug/env`

返回后端运行环境与配置快照（`data`）：

| 字段 | 内容 |
| --- | --- |
| `runtime` | `python`、`executable`、`platform`、`root`、`cwd` |
| `packages` | `fastapi`、`uvicorn`、`pydantic`、`numpy`、`pillow`、`torch`、`ultralytics`、`onnxruntime`、`onnx` 版本（未安装为 `null`） |
| `gpu` | `torch`、`cuda_available`、`cuda_version`、`device_count`、`devices`（无 torch 时含 `error`） |
| `dataset` | `images_dir`、`labels_dir`、`flat_images`、`labeled`、`unlabeled`、`empty_labels`、`label_bytes`、`splits`（各划分 `images`/`labels` 计数）、`unlabeled_samples`、`ready` |
| `models` | 每个模型版本目录的 `version`、`dir`、`created_at`、`base_weights`、`variant`、`imgsz`、`metrics_val`、`onnx`（`head` / `output_shape` / `exported_at` 或 `null`）、`weights[]`（`name`/`path`/`size_mb`/`modified`）、`reports[]` |
| `hard_examples` | 难例库 `root`、`total`、`buckets`（一级桶 → 类别 → 样本数） |
| `train_config` | `configs/train.yaml` 的 `experiment`/`model`/`train`/`export`/`dataset`/`eval`/`output` 配置块 |
| `server` | 服务配置快照；其中 `backend`/`model_version`/`device`/`imgsz` 以运行中的检测器实际值为准，另有 `configured_backend`、`model_path`、`conf_threshold`、`iou_threshold`、`two_stage`、`crop_pad_ratio`、`associate`、`inference_concurrency`、`hard_example_capture` 等 |
| `debug` | `job_dir`、`max_running_jobs` |
| `classes` / `classes_version` | 类别表（含 `group`、`color`）与版本号 |

### 4.3 数据集图片列表 `GET /api/v1/debug/dataset/images`

**Query 参数**

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `split` | string | `""` | `train` / `val` / `test`；空 = 扁平原始目录（为空但已划分时汇总各 split，路径带 `split/` 前缀）；非法值 422 |
| `q` | string | `""` | 文件名/相对路径子串过滤（大小写不敏感） |
| `limit` | int | `60` | 每页条数，1~200 |
| `offset` | int | `0` | 偏移量，≥ 0 |

**响应 `data`**

```json
{
  "total": 120,
  "offset": 0,
  "limit": 60,
  "items": [
    {
      "path": "batch01_img0001.jpg",
      "name": "batch01_img0001.jpg",
      "split": "",
      "size_kb": 152.3,
      "has_label": true,
      "label_lines": 5
    }
  ]
}
```

### 4.4 数据集图片原图 `GET /api/v1/debug/dataset/image`

**Query 参数**：`path`（必填，相对 images 根的路径）

- 成功返回图片二进制（`FileResponse`，媒体类型按扩展名推断，`Cache-Control: no-store`），**不是** JSON 外壳
- 路径校验：不接受绝对路径与 `..`，后缀须为图片扩展名；越界/不存在：422 / 415 / 404
- 数据集根目录：`SUITCASE_DEBUG_DATASET_DIR`，空则取 `configs/train.yaml` 的 `dataset.root`（默认 `datasets`）

### 4.5 数据集标注（GT）`GET /api/v1/debug/dataset/label`

**Query 参数**：`path`（必填，与 4.4 相同）

**响应 `data`**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `exists` | bool | 标注文件（同路径 `.txt`）是否存在 |
| `boxes` | array | 解析出的框：`{class_id, cx, cy, w, h, line}`（归一化中心点与宽高） |
| `invalid` | array | 无法解析的行：`{line, raw}` |
| `image` | string | 图片文件名 |
| `label_file` | string | 标注文件名 |
| `error`（仅读取失败时） | string | 读取/解析错误信息 |

### 4.6 调试推理 `POST /api/v1/debug/infer`

`multipart/form-data` 请求；`file` 与 `dataset_path` 二选一，都不传返回 400。

| 表单字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `file` | file | — | 上传图片 |
| `dataset_path` | string | — | 或选数据集图片（相对 images 根的路径，校验同 4.4） |
| `conf` | float | 沿用服务配置 | 置信度阈值覆盖，0~0.99 |
| `iou` | float | 沿用服务配置 | NMS IoU 阈值覆盖，0.01~0.99 |
| `imgsz` | int | 沿用服务配置 | 推理分辨率覆盖，320~3840 |
| `two_stage` | bool | 沿用服务配置 | 两阶段裁剪检测开关覆盖 |
| `associate` | bool | 沿用服务配置 | 部件-箱体关联开关覆盖 |
| `visualize` | bool | `false` | 是否返回服务端渲染标注图 base64 |

**响应 `data`**

| 字段 | 说明 |
| --- | --- |
| `result` | 单图推理结果，结构与 3.1 `DetectData` 相同 |
| `detector` | 本次实际使用的检测器元信息：`backend`、`model_version`、`model_file`、`device`、`imgsz`、`conf_threshold`、`iou_threshold`、`two_stage`、`crop_pad_ratio`、`associate`、`load_time_ms`、`warmup_ms`、`loaded_at`、`cache_hit`；当 `imgsz` 覆盖未生效（如静态 ONNX）时额外含 `imgsz_override_ineffective: true` |
| `detections_by_class` | 按 `class_name` 统计的检出数量 |
| `cache` | `{size, capacity}`：调试检测器缓存占用（容量固定 3，LRU） |
| `source` | `{kind: "upload" \| "dataset", name: "..."}` |

**行为说明**

- 覆盖参数不会影响线上主检测器（`app.state.detector`），不同参数组合各自缓存独立检测器
- 调试推理**不写难例库**、不占用全局推理并发信号量
- 图片为空 400、超过大小上限 413、检测器加载失败 422

### 4.7 清空调试检测器缓存 `POST /api/v1/debug/detectors/reload`

无请求参数。清空缓存后下次调试推理重新发现 `models/*/weights/` 下的权重（训练/导出后无需重启服务）。

**响应 `data`**：`{"cleared": <清掉的检测器份数>, "models": [<模型清单，结构同 4.2 models>]}`

### 4.8 脚本任务：列表 `GET /api/v1/debug/tasks`

返回任务摘要列表（新的在前，不含日志正文），`data` 为任务对象数组，字段见 4.10 的任务对象（不含 `lines` / `next_cursor`）。

### 4.9 脚本任务：启动 `POST /api/v1/debug/tasks`

启动训练 / 评估 / 导出脚本（HTTP 202）。仅接收结构化参数，argv 由服务端拼装，不接受命令行字符串。

**请求体（`DebugTaskRequest`）**

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `kind` | string | 必填 | `train` / `evaluate` / `export` |
| `epochs` | int \| null | `null` | 覆盖 `train.epochs`，1~500 |
| `batch` | int \| null | `null` | 覆盖 `train.batch`，1~256 |
| `imgsz` | int \| null | `null` | 覆盖 `model.imgsz`（导出时=导出分辨率），320~3840 |
| `device` | string \| null | `null` | 覆盖 `train.device`：`auto` / `cpu` / `cuda` / `cuda:0` / `0` 等 |
| `resume` | bool | `false` | 从上次中断处继续训练 |
| `allow_random_split` | bool | `false` | 文件名无批次前缀时允许随机划分（评估会偏乐观） |
| `split` | string | `"test"` | 评估数据集划分：`train` / `val` / `test`（仅 evaluate 使用） |
| `weights` | string | `""` | 仅 evaluate / export 使用；须为仓库内相对路径（禁止绝对路径与 `..`），后缀 `.pt` / `.onnx`；空 = 脚本自动发现最新版本 |
| `head` | string | `"one-to-many"` | 导出头形态：`one-to-many`（需 NMS）/ `end-to-end`（免 NMS） |
| `no_dynamic` | bool | `false` | 导出时关闭动态 batch |

**响应 `data`**：任务对象（含 `lines` 与 `next_cursor`，见 4.10）

**错误**：请求体校验失败 422；并发运行任务数达到 `SUITCASE_DEBUG_MAX_RUNNING_JOBS`（默认 1）返回 429；打包版（无 `scripts/`）会拒绝脚本任务并返回 400。

### 4.10 脚本任务：状态与增量日志 `GET /api/v1/debug/tasks/{job_id}`

**路径参数**：`job_id`（形如 `dbg-<12位hex>`）  
**Query 参数**：`cursor`（int，默认 0，≥ 0；传上次响应的 `next_cursor` 以只取新增日志行）

**响应 `data`（任务对象）**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `job_id` | string | 任务 id |
| `kind` | string | `train` / `evaluate` / `export` |
| `params` | object | 请求参数快照（未传的 null 字段不出现） |
| `command` | string[] | 服务端拼装的完整 argv |
| `status` | string | `PENDING` / `RUNNING` / `SUCCEEDED` / `FAILED` / `CANCELLED` |
| `created_at` / `started_at` / `finished_at` | float \| null | Unix 时间戳（秒） |
| `duration_seconds` | float | 任务耗时（运行中实时增长） |
| `exit_code` | int \| null | 子进程退出码 |
| `error` | string \| null | 失败原因 |
| `total_lines` | int | 历史累计日志行数 |
| `log_file` | string | 日志文件名 `<job_id>.log`（相对 `SUITCASE_DEBUG_JOB_DIR`） |
| `lines` | string[] | 本次增量日志行：返回 `cursor` 之后的新增行；本接口始终包含该字段 |
| `next_cursor` | int | 下次轮询应传的绝对行号；本接口始终包含该字段 |

说明：本接口 `cursor` 默认 `0`，因此始终返回 `lines` 与 `next_cursor`（`cursor=0` 时即当前可见全部日志的副本）。任务列表与停止接口返回的任务对象不含这两个字段；启动接口返回的初始快照含 `lines: []`、`next_cursor = total_lines`。任务不存在返回 404。

### 4.11 脚本任务：停止 `POST /api/v1/debug/tasks/{job_id}/stop`

结束整棵进程树（含 dataloader worker 等子进程），任务状态置为 `CANCELLED`。返回更新后的任务对象（不含 `lines` / `next_cursor`）。任务不存在 404；任务已结束返回 400。

### 4.12 脚本任务：下载日志 `GET /api/v1/debug/tasks/{job_id}/log`

返回 `text/plain; charset=utf-8` 的完整日志，带 `Content-Disposition: attachment; filename="<job_id>.log"`。任务不存在 404。

---

## 5. 相关运行配置（前缀 `SUITCASE_`）

优先级：进程环境变量 > 仓库根目录 `.env` > 代码默认值。`.env` 按启动进程的工作目录读取，需从仓库根目录启动服务。完整清单见 `.env.example`。

### 5.1 模型与推理

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SUITCASE_BACKEND` | `auto` | `auto` / `ultralytics` / `onnx` / `mock` |
| `SUITCASE_MODEL_PATH` | 空 | 显式权重文件；空则自动发现 `models/*/weights/`：每个版本目录内按 `model.onnx > best.onnx > best.pt > last.pt` 取一个（`ultralytics` 后端只认 `best.pt > last.pt`），跨版本取修改时间最新者 |
| `SUITCASE_MODEL_VERSION` | 空 | 覆盖展示的模型版本名 |
| `SUITCASE_CLASSES_FILE` | `configs/classes.yaml` | 类别表文件 |
| `SUITCASE_DEVICE` | `auto` | `auto` / `cpu` / `cuda` / `cuda:0` |
| `SUITCASE_CONF_THRESHOLD` | `0.25` | 置信度阈值 |
| `SUITCASE_IOU_THRESHOLD` | `0.7` | NMS IoU 阈值 |
| `SUITCASE_INFERENCE_IMAGE_SIZE` | `1280` | 推理分辨率 |
| `SUITCASE_INFERENCE_CONCURRENCY` | `2` | 同时推理图片数上限（全局信号量） |
| `SUITCASE_WARMUP_ENABLED` | `true` | 启动期 dummy 预热推理 |
| `SUITCASE_ASSOCIATE` | `false` | 部件-箱体几何关联（开启后 `suitcase_id` 填充 `1~N` / `-1`） |
| `SUITCASE_TWO_STAGE` | `false` | 两阶段裁剪检测 |
| `SUITCASE_CROP_PAD_RATIO` | `0.15` | 两阶段裁剪主体框外扩比例 |

### 5.2 输入规格

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SUITCASE_MAX_UPLOAD_MB` | `20` | 单图大小上限（MB） |
| `SUITCASE_MAX_IMAGE_LONG_SIDE` | `6000` | 长边上限（像素） |
| `SUITCASE_MAX_IMAGE_PIXELS` | `80000000` | 解码前像素总数上限 |
| `SUITCASE_DOWNSCALE_OVERSIZE` | `true` | 超长边时压缩（`false` 则 413 拒绝） |
| `SUITCASE_MIN_IMAGE_LONG_SIDE` | `1280` | 长边建议下限（仅告警） |

### 5.3 批量 / 路径引用

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SUITCASE_BATCH_MAX_IMAGES` | `100` | 单次批量图片数上限 |
| `SUITCASE_BATCH_MAX_REQUEST_MB` | `50` | 批量请求体大小上限（MB） |
| `SUITCASE_BATCH_FETCH_TIMEOUT_SECONDS` | `30` | 拉取 http 引用超时（秒） |
| `SUITCASE_BATCH_URL_ALLOW_PRIVATE_IP` | `true` | 批量/路径接口 http 引用是否允许环回与私网地址（链路本地/元数据等始终拒绝） |
| `SUITCASE_BATCH_LOCAL_DIR` | 空 | 批量/路径接口本地路径白名单目录；空 = 禁止本地路径引用 |
| `SUITCASE_BATCH_MAX_ACTIVE_JOBS` | `4` | 并发批量任务上限（超出 429） |
| `SUITCASE_JOB_TTL_SECONDS` | `86400` | 批量任务结果保留时长（秒） |
| `SUITCASE_BATCH_STATE_DIR` | `data/batch_jobs` | 批量任务状态落盘目录 |

### 5.4 难例回流

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SUITCASE_HARD_EXAMPLE_CAPTURE` | `true` | 难例触发捕获并落盘（旁路，不影响响应） |
| `SUITCASE_HARD_EXAMPLE_DIR` | `data/hard_examples` | 难例库目录 |

### 5.5 调试台与其他

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `SUITCASE_DEBUG_PAGE_ENABLED` | `true` | 调试台总开关；生产务必设 `false` |
| `SUITCASE_DEBUG_ALLOW_REMOTE` | `false` | 是否允许非本机访问调试台（默认仅回环） |
| `SUITCASE_DEBUG_DATASET_DIR` | 空 | 调试页数据集根目录；空 = 取 `configs/train.yaml` 的 `dataset.root` |
| `SUITCASE_DEBUG_JOB_DIR` | `data/debug_jobs` | 调试脚本任务日志落盘目录 |
| `SUITCASE_DEBUG_MAX_RUNNING_JOBS` | `1` | 同时运行的调试脚本任务上限 |
| `SUITCASE_LOG_LEVEL` | `INFO` | 日志级别（`DEBUG` / `INFO` / `WARNING` / `ERROR`） |

---

## 6. 在线文档

服务启动后可访问：

| 地址 | 说明 |
| --- | --- |
| `http://127.0.0.1:8000/docs` | Swagger UI（可在线试调） |
| `http://127.0.0.1:8000/redoc` | ReDoc 文档 |
| `http://127.0.0.1:8000/openapi.json` | OpenAPI 3 JSON（可导入 Postman / Apifox / 代码生成器） |

说明：在线文档由 FastAPI 根据路由与 Pydantic 模型自动生成，业务接口的请求/响应模型完整；调试接口的响应多为 `dict`，字段细节以本文第 4 节为准。
