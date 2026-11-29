# Manga Translator Lite：单本翻译服务与 MCP 需求设计

日期：2026-11-29。状态：**需求定稿（待实现）**。

本文定义 `manga-translator-lite`（下文简称 **MTL**）从“批量目录 CLI 工具”演进为“**面向单本 CBZ 的独立翻译服务（MCP 控制面 + HTTP 数据面 + 内嵌 Web 精修器）**”的需求与接口契约。它是 Viora 漫画翻译插件（见 `viora/docs/comic-translator.md`）的上游引擎，同时也支持 Claude Code / Cursor 等任意 MCP 客户端直接调用。

---

## 1. 目标与架构定位

MTL 以**独立常驻服务**形式运行（典型拓扑：局域网内带 GPU / Apple Silicon 的机器运行 MTL，另一台机器或 NAS 运行 Viora），采用**一核两面**设计：

```text
                ┌─────────────────────────────────────────────┐
                │          MTL Server (独立 Python 服务)        │
                │                                             │
  MCP Client ───┼──▶ /mcp (Streamable HTTP)     [控制面]       │
  (Viora插件/AI)│    任务管理、流水线调度、参数、单页/整本重做  │
                │                                             │
  HTTP Client ──┼──▶ /api/tasks/*               [数据面]       │
  (Viora插件)   │    大文件 CBZ 流式上传与成品 CBZ 流式下载     │
                │                                             │
  内嵌 Web UI ──┼──▶ /editor?t=<token>&embed=1  [交互精修面]   │
  (Viora iframe)│    复用 editor.html 画布、排版预览、单页重做  │
                └──────────────────────┬──────────────────────┘
                                       ▼
                        受管单本工作区 (Managed Workspace)
```

### 核心原则
1. **单本任务隔离**：从过去的 `in/<folder>` 批量目录模式，升级为以 `task_id` 为粒度的受管单本工作区；1 本原书对应 1 个 `task_id`，同一任务下可并存多门目标语言（复用 `clean/` 擦除底图与跨语种参考翻译）。
2. **控制面与数据面分离**：MCP（JSON-RPC）只传输 `task_id`、参数、状态与摘要，绝不通过 JSON 传 base64 大文件；几百 MB 的 CBZ 上传和成品下载统一走同源 HTTP 流式接口。
3. **支持按任务/单页调参**：发起翻译与重做时必须允许覆盖关键参数，并保留扩展槽，直接决定后续人工 Review 的工作量。
4. **工作区持久保留**：渲染完成品后不自动销毁工作区，支持随时回到编辑器返工重渲或追加翻译其他语言；仅在显式调用删除时清理。

---

## 2. 受管单本工作区设计

服务启动时指定一个数据根目录（如 `--data-dir ./mtl_data`），内部目录结构完全由服务托管，**无需用户手动维护或关心**：

```text
<data-dir>/
├── config.toml                     # 全局默认配置（模型、API Key、默认检测器/OCR/渲染）
├── presets.json                    # 可选：用户自定义参数预设
└── tasks/
    └── <task_id>/                  # UUID 或短唯一 ID，1 本原书 = 1 个目录
        ├── meta.json               # 任务元信息：标题、原文件名、页数、创建时间、参数覆盖、各语言状态、token
        ├── source.cbz              # 原始上传的 CBZ（用于整本/单页重新解包提取，支持删图重做）
        ├── raw/                    # 解包后的原图（按自然顺序编号，0000.jpg ...）
        ├── clean/                  # extract 产出的擦除底图
        ├── clean.bak.NNN/          # reclean / redo 的备份（受控上限）
        ├── pages.json              # 页面几何、文本块、擦除区域、渲染参数（单一事实源）
        ├── story.txt               # 剧情大纲/角色设定（可选，手写或自动摘要）
        ├── story/                  # 多章节大纲（如有章节标记）
        ├── translations/
        │   ├── CHS.json            # 各目标语言独立存放
        │   ├── CHS.reviewed        # 审校标记（跨语种参考依据）
        │   └── ENG.json
        └── exports/
            ├── CHS.cbz             # 对应语种最近一次渲染打包的成品 CBZ
            └── ENG.cbz
```

### 约束
- 同一 `task_id` 下多个目标语言共享 `raw/`、`clean/`、`pages.json` 几何与 `story.txt`。
- 工作区由 MTL 自身管理生命周期；提供查询磁盘占用与显式删除 `task_id` 的 MCP 工具。

---

## 3. 认证、部署与网络边界

- **监听与部署**：支持局域网监听（如 `--host 0.0.0.0 --port 8765`），与 Viora 往往位于局域网内不同机器。
- **统一鉴权**：
  - 控制面（`/mcp`）与数据面（`/api/tasks/*`）统一使用 **Bearer Token**（`Authorization: Bearer <token>`），启动时从配置或环境变量读取。
  - 内嵌编辑器（`/editor`）使用 per-task 签发的访问 token（`?t=<task_token>&embed=1`），并在被反向代理时支持通过请求头或 query 鉴权。
- **健康检查**：`GET /health`（可不鉴权或轻量鉴权），返回服务版本、GPU/后端可用性、当前排队任务数，供 Viora 插件配置页检测连通性。
- **反向代理友好**：`/editor` 及其静态资源、API 请求全部使用**相对路径**（`./api/...`），禁止写死 `http://localhost:...`，确保经由 `viora-server` 反向代理后所有资源、SSE 与接口均正常工作。

---

## 4. HTTP 数据面接口

| 方法与路径 | 说明 |
|---|---|
| `GET /health` | 服务健康与运行环境信息（版本、设备 CUDA/MPS/CPU、活跃任务数）。 |
| `POST /api/tasks/upload` | 流式上传一本 CBZ（`multipart/form-data` 或 `application/octet-stream` + 请求头带文件名/标题），服务端校验合法 zip 与图片页并解压到 `tasks/<task_id>/raw/`，返回 `{ task_id, title, page_count, editor_token }`。 |
| `GET /api/tasks/{task_id}/exports/{lang}.cbz` | 流式下载已渲染打包的成品 CBZ，支持 `Content-Length` 与 SHA-256 响应头校验。 |
| `GET /editor` 及 `/api/*` | 现有 `server.py` 的编辑器静态页与任务内读写/缩略图/SSE 接口（适配单本工作区与 `?embed=1`）。 |

---

## 5. MCP 控制面工具清单（Streamable HTTP `/mcp`）

MCP 端点挂在 `/mcp`，所有长耗时操作（`extract`、`translate`、`review`、`render`、`restart_task`、`redo_page`）均**异步入队**并立即返回 `job_id`，客户端通过 `get_job` 轮询或 SSE 获取进度与日志，避免 HTTP/MCP 超时。

### 5.1 能力发现与预设
| 工具 | 入参 | 返回 | 说明 |
|---|---|---|---|
| `get_capabilities` | 无 | `{ version, device, languages, detectors, ocr_engines, translators, presets, param_schema }` | 返回服务端支持的语言列表、可用检测器/OCR/翻译器、预设模板列表以及可扩展参数定义。Viora 据此动态渲染发起弹窗，不硬编码模型名。 |

### 5.2 任务管理
| 工具 | 入参 | 返回 | 说明 |
|---|---|---|---|
| `list_tasks` | `{ limit?, offset? }` | `{ tasks: [{ task_id, title, page_count, languages, disk_bytes, updated_at }] }` | 列出受管工作区内的任务摘要。 |
| `get_task` | `{ task_id }` | 任务详情（含各语种进度、QA 溢出统计、当前生效参数覆盖、最近 `job_id`） | 查询单本任务状态。 |
| `delete_task` | `{ task_id }` | `{ deleted: true, freed_bytes }` | 显式删除整个工作区（进行中的 job 需先取消或拒绝）。 |

### 5.3 流水线执行与参数覆盖

#### 常用参数覆盖（`params` 对象）
第一版明确暴露以下高频参数，并预留 `extra` 字典透传其余 `config.toml` 字段（保留扩展能力）：

```jsonc
{
  "preset": "manga_standard",       // 可选：预设名，作为基线；下面显式字段覆盖预设
  "target_lang": "CHS",             // 目标语言
  "source_lang": "auto",            // 源语言提示
  "detector": "ctd",                // 主检测器
  "secondary_detector": "none",     // 辅助检测器（如 rtdetr）
  "detection_size": -1,             // -1 自动，或 1536/2048/2560
  "ocr": "48px",                    // 32px | 48px | 48px_ctc | mocr
  "profile": "manga",               // manga | magazine | general
  "use_vision": false,              // 翻译时是否附带原图
  "reference_langs": "auto",        // "auto" | "none" | ["CHS", ...]
  "box_scale": 1.0,                 // 排版框缩放倍率
  "extra": {}                       // 扩展槽：透传高级 config.toml 键值（如 text_threshold、inpainting_size 等）
}
```

#### 流水线工具
| 工具 | 入参 | 返回 | 说明 |
|---|---|---|---|
| `run_pipeline` | `{ task_id, target_lang, stop_after: "extract" \| "translate" \| "render", params? }` | `{ job_id }` | 单本一键执行到指定阶段。Viora 发起翻译时通常设 `stop_after: "translate"`，跑完即停在人工 Review 状态。 |
| `run_extract` | `{ task_id, params?, overwrite?: false }` | `{ job_id }` | 单独执行检测 + OCR + 擦除；`overwrite: true` 时保留 IoU 可匹配的旧译文。 |
| `run_translate` | `{ task_id, target_lang, params?, start_index?, overwrite?: false }` | `{ job_id }` | 单独执行翻译（增量模式默认保留手改块 `edited: true`）。 |
| `run_review` | `{ task_id, target_lang, overwrite?: false }` | `{ job_id }` | 可选：整本故事上下文润色。 |
| `run_render` | `{ task_id, target_lang, params?, pack_cbz?: true, check?: false }` | `{ job_id }` | 执行排版渲染并打包为 `exports/<target_lang>.cbz`，完成后可通过数据面下载。 |

### 5.4 重做能力（核心需求）

| 工具 | 入参 | 返回 | 说明 |
|---|---|---|---|
| `restart_task` | `{ task_id, target_lang, params, keep_story?: true, keep_edited?: false, stop_after?: "translate" }` | `{ job_id }` | **整本放弃重做**：应用新的参数覆盖，重新执行 `extract` → `translate`。<br>- `keep_story`: 是否保留已编辑的 `story.txt`（默认 `true`）；<br>- `keep_edited`: 是否按空间 IoU 尝试保留已人工编辑过的块（默认 `false`，彻底重来）。 |
| `redo_page` | `{ task_id, page_index, target_lang, params?, context_pages?: 3, retranslate?: true }` | `{ job_id }` | **单页 Redo**（识别 + 擦除重绘 + 带上下文重译）：<br>1. 使用新参数（或任务当前参数）对第 `page_index` 页单独重跑检测、OCR、掩码细化与 Inpainting，替换该页的 `clean` 图与 `blocks`；<br>2. 若 `retranslate: true`，仅重译第 `page_index` 页；<br>3. **上下文保留规则**：翻译 prompt 必须载入当前 `story.txt`（及对应章节大纲）、**前面紧邻的 `N` 页（默认由 `context_pages` 指定，跨章节边界时按章截断）已有的 `source -> translation`**，以及跨语种参考译文（如启用）；<br>4. **不级联**：绝不自动重译 `page_index + 1` 及后续页面，保护后续人工 Review 成果。 |
| `reclean_page` | `{ task_id, page_index, redetect?: true, params? }` | `{ job_id }` | **单页轻量补擦**：复用 `reclean.py` 能力，仅清除残余原文像素，不动 `blocks` 几何与任何译文。 |

### 5.5 审校、编辑器与作业查询

| 工具 | 入参 | 返回 | 说明 |
|---|---|---|---|
| `get_qa_summary` | `{ task_id, target_lang }` | `{ total_pages, translated_blocks, untranslated_blocks, overflow_blocks, small_font_blocks, problem_pages: [{ page_index, issues }] }` | 获取当前译本的质量与溢出块汇总，供 Viora 在任务卡片展示。 |
| `get_editor_url` | `{ task_id, target_lang, embed?: true }` | `{ relative_url, task_token }` | 返回该任务的编辑器相对路径（如 `/editor?t=<token>&lang=CHS&embed=1`），供 Viora 反向代理内嵌打开。 |
| `get_job` | `{ job_id }` | `{ job_id, task_id, stage, status, progress, current_page, total_pages, message, error?, result? }` | 查询异步作业进度与结果。 |
| `cancel_job` | `{ job_id }` | `{ cancelled: true }` | 取消排队中或执行中的作业（安全中断并释放 GPU 显存）。 |

---

## 6. `editor.html` 内嵌模式（`?embed=1`）改造需求

为保证在 Viora 弹窗内嵌入时整体性强、无违和感，`editor.html` 需支持 `embed=1` 查询参数：

1. **界面精简**：
   - 隐藏多任务侧栏、任务切换下拉、Task Merge、独立服务器 URL 复制等批量管理入口；
   - 默认锁定当前 `task_id` 与 `lang`（若该任务已存在多个语种，可保留轻量语种切换器）。
2. **新增交互入口**：
   - **页面工具栏新增「Redo Page」按钮**：打开轻量参数覆写弹窗（检测器、辅助检测器、`detection_size`、`text_threshold`、OCR、是否重译），触发单页 `redo_page` 作业并在完成后**局部刷新当前页画布与文本块**（无需整页 reload）；同时提供「Reclean」一键补擦。
   - **顶栏新增「Restart Book (Adjust Params)」动作**：打开整本调参重做确认框（含 `keep_story` / `keep_edited` 开关）。
   - **顶栏主动作按钮「Save & Render to Viora」**：先保存未落盘译文，再通知宿主（或触发 `run_render`）进入渲染与回流导入。
3. **快捷键与 `Esc` 协同（适配 Viora 硬规则）**：
   - 当编辑器内存在活动弹窗、搜索框焦点、区域编辑模式选中态时，`Esc` 由 `editor.html` 内部消费（关闭子弹窗 / 取消选中）；
   - 当编辑器处于空闲态按 `Esc` 时，通过 `window.parent.postMessage({ type: "mtl:request-close", dirty: <bool> }, "*")` 通知 Viora 宿主关闭弹窗（若 `dirty: true`，由宿主或编辑器先做未保存确认）。
4. **`postMessage` 事件约定**：
   - 编辑器 → 宿主：`mtl:ready`、`mtl:dirty-change`（未保存状态变化）、`mtl:request-close`、`mtl:render-requested`、`mtl:job-started`、`mtl:job-finished`。
   - 宿主 → 编辑器：`mtl:host-theme`（同步浅色/深色主题）、`mtl:check-close`（宿主点 `×` 时询问是否允许关闭或先保存）。

---

## 7. 任务排队与资源约束

- **GPU 串行队列**：`extract`、`redo_page`、`reclean_page`、`render` 等涉及本地 GPU/显存的步骤默认走单槽串行执行器，防止并发 OOM；每次阶段结束沿用现有显存释放机制。
- **LLM 翻译并发**：`translate` / `review` 属于网络 I/O，可与 GPU 队列分离（受配置并发上限控制）。
- **幂等与断点恢复**：服务重启后，未完成的 `running` 作业标记为 `failed`（原因 `server_restarted`），工作区已有文件保持完整，调用方可安全重跑。

---

## 8. 验收标准（MTL 侧）

1. 能通过 HTTP 流式上传一本 ≥100MB 的 CBZ 并创建受管单本工作区，无需手动创建 `in/`/`work/` 目录。
2. 能通过 MCP `run_pipeline(stop_after="translate")` 带自定义参数覆盖跑完提取与翻译，并用 `get_job` 观察到逐页进度。
3. 对第 $k$ 页执行 `redo_page` 后：第 $k$ 页的 `clean` 图和 `blocks` 按新参数更新；翻译请求实际携带了 `story.txt` 与前 $N$ 页的 `source -> translation`；第 $k+1$ 页及之后页面字节级未被改动。
4. 执行 `restart_task` 后，新参数生效，且 `keep_story` / `keep_edited` 行为符合预期。
5. `editor.html?embed=1` 在经由反向代理访问时，画布预览、保存、单页 Redo、`Esc` 协同和渲染触发全部正常，无硬编码绝对 URL。
6. `run_render` 产出合法 CBZ，并通过 HTTP 流式下载验证 SHA-256 一致。
