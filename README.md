# 掌柜智库 · 金融知识库问答系统

**基于 LangGraph 的金融文档 RAG 系统：从 PDF / Markdown 入库，到主体识别、多路召回、重排、流式问答与引用溯源，形成完整闭环。**

`Python 3.12` · `FastAPI` · `LangGraph` · `BGE-M3` · `Milvus` · `MinIO` · `MongoDB`

掌柜智库面向金融资料查询与解释场景：把产品说明、风险揭示、公告、政策文件等非结构化材料整理成可检索的知识库，再通过多轮问答帮助普通用户理解其中的产品规则、金融术语、业务流程和风险提示。系统不提供个性化投资建议，也不承诺收益；回答以检索到的资料为依据，并给出来源文件。

## 能力总览

- **文档入库**：支持 PDF 与 Markdown。PDF 经 MinerU 转为 Markdown；文档内的引用图片由视觉模型生成摘要并上传 MinIO，替换为可访问的图片链接。
- **结构化切分**：按 Markdown 标题层级组织正文，保留章节路径；对超长段落递归切分，并合并过短片段，最终生成带 `file_title`、`parent_title`、`part` 等元数据的知识切片。
- **主体识别**：导入时用 LLM 识别文档对应的金融主体；查询时结合会话历史改写问题，并从问题中抽取金融主体进行向量匹配。
- **多路召回**：对同一问题并行执行 BGE-M3 混合检索、HyDE 假设答案检索，以及可选的百炼 MCP 联网搜索。
- **融合与精排**：本地两路结果按排名做加权 RRF，再与联网结果一起交给 `bge-reranker-large` 打分；按分数断层动态截断 Top K。
- **可追溯回答**：回答提示词约束输出结构与金融合规边界，要求信息不足时使用固定话术，并在末尾给出实际参考的文件来源。
- **流式与多轮**：FastAPI + SSE 增量输出；MongoDB 保存用户与助手消息，供下一轮问题改写和回答上下文使用。
- **可降级运行**：联网搜索不可用时跳过联网路径，仍使用本地知识库完成问答。

## 系统架构

### 文档导入链路

```mermaid
flowchart LR
    A["PDF / Markdown"] --> B{"入口检查"}
    B -->|PDF| C["MinerU 解析为 Markdown"]
    B -->|Markdown| D["Markdown 与引用图片"]
    C --> D
    D --> E["VLM 图片摘要<br/>上传 MinIO"]
    E --> F["标题感知分块<br/>递归切分与短块合并"]
    F --> G["金融主体识别"]
    G --> H["BGE-M3<br/>稠密 + 稀疏向量"]
    H --> I[("Milvus<br/>kb_item_names / kb_chunks")]
```

导入图由 LangGraph 编排，节点顺序为：`node_entry →（可选）node_pdf_to_md → node_md_img → node_document_split → node_item_name_recognition → node_bge_embedding → node_import_milvus`。上传服务为每个文件启动一个后台导入任务，并在内存中维护 `running_list` / `done_list`，供前端轮询展示处理进度。

### 查询问答链路

```mermaid
flowchart LR
    A["问题 + session_id"] --> B["读取历史并改写问题<br/>抽取金融主体"]
    B --> C{"主体匹配结果"}
    C -->|"0.60–0.70 仅候选"| E["生成主体澄清反问"] --> J["答案输出"]
    C -->|"≥ 0.70 已确认"| D["进入检索"]
    C -->|"无匹配：全库检索"| D
    D --> F1["直接混合检索"]
    D --> F2["HyDE 假设答案检索"]
    D --> F3["百炼 MCP 联网搜索（可选）"]
    F1 --> G["加权 RRF<br/>本地两路，取 Top 5"]
    F2 --> G
    G --> H["合并联网结果<br/>Cross-Encoder 精排，动态 Top K"]
    F3 --> H
    H --> I["LLM 生成回答<br/>结论 / 风险提示 / 引用来源"]
    I --> J["SSE 流式输出并写入 MongoDB"]
```

查询图入口为 `node_item_name_confirm`。如果节点产生了一条澄清反问，图直接进入 `node_answer_output` 保存并输出该反问；否则并行执行三个检索节点，经 `node_rrf → node_rerank → node_answer_output` 完成回答。

## 核心实现

### 1. 文档解析与图片理解

- `api/file_import_service.py` 接收多文件上传，按日期与任务 ID 建立输出目录，并为每个文件异步执行导入图。任务失败时状态会被置为 `failed`，异常日志不会阻断其他文件的后台任务。
- `node_pdf_to_md` 调用 MinerU 批量接口上传 PDF，轮询解析结果并下载 ZIP，将解压后的 Markdown 与图片资源保存在文档目录中。
- `node_md_img` 在 Markdown 中查找实际引用的图片，通过视觉模型生成简短摘要，上传至 MinIO 后替换为图片 URL。单张图片处理失败时会退化为文件名摘要，不会导致整篇文档导入失败。

### 2. 标题感知的分块策略

`node_document_split` 并不直接按固定长度截断全文，而是先维护 Markdown 标题栈，将正文归属到标题路径，再分段：

| 参数 | 值 | 作用 |
| --- | --- | --- |
| `CHUNK_SIZE` | 600 | 超长片段的递归切分目标长度 |
| `CHUNK_OVERLAP` | 50 | 相邻切片保留的重叠字符数 |
| `CHUNK_MIN` | 400 | 过短片段的合并阈值 |
| `CHUNK_MAX_SIZE` | 1000 | 合并时的长度上限 |

切片保留文件名、父级标题、标题路径和分段序号；切分结果同时备份为同名 JSON，便于排查和重跑节点。

### 3. 金融主体识别与消歧

导入时，`node_item_name_recognition` 读取文档前部切片，通过 LLM 识别正式金融主体名称，并把主体向量写入 `item_name_collection`（`kb_item_names`）。查询时，`node_item_name_confirm` 结合最近会话历史：

1. 让 LLM 输出重写后的问题和可能的金融主体名称；
2. 用 BGE-M3 编码候选主体，在主体集合中做稠密 + 稀疏混合检索；
3. 阈值 **0.70**：视为已确认，限定后续检索的主体；
4. 阈值区间 **[0.60, 0.70)**：询问用户具体指哪一个主体；
5. 没有匹配：不直接拒答，而是保留改写后的问题，以空主体列表在知识库全范围内检索。

多轮追问中的代词和省略成分会在问题改写阶段尽量依据历史补全；主体识别失败时，导入节点会回退到文件标题。

### 4. 混合检索与 HyDE

- **直接检索**：`node_search_embedding` 用 BGE-M3 同时生成查询的稠密向量与稀疏向量，在切片集合上执行混合搜索，权重为 `(0.5, 0.5)`，每路取 5 条。
- **HyDE 检索**：`node_search_embedding_hyde` 先让 LLM 生成一段假设性答案，再对“原始改写问题 + 假设答案”做向量化与同样的混合搜索。
- 若已经确认主体，检索会按 `item_name` 过滤；若主体为空，则不加过滤，覆盖全库。
- **联网搜索**：`node_web_search_mcp` 通过 Streamable HTTP 连接百炼 WebSearch MCP，调用 `bailian_web_search` 获取最多 5 条网页结果。该节点受 `WEB_SEARCH_ENABLE` 控制；未启用、网络异常或接口报错时只记录告警并返回空列表。

### 5. RRF 融合与动态重排

`node_rrf` 当前融合两路本地检索结果：

```text
score(chunk) = Σ 0.5 × 1 / (60 + rank)，rank 从 1 开始
```

按 `chunk_id` 去重并累加分数，按分数降序保留前 5 个切片。联网搜索文档不参与 RRF，而是在重排前与本地 RRF 结果合并。

`node_rerank` 使用 `bge-reranker-large` 对“问题—切片”逐条打分：

- 候选上限为 10 条；对过长文本，在超过 token 预算时先调用 LLM 压缩待打分文本；
- 按重排分数降序排列；
- 从第 1 名开始检查相邻分数差：绝对差超过 `0.5`，或相对当前分数的降幅超过 `25%` 时截断；否则保留所有候选（最多 10 条）；
- 合并阶段保留 `file_title`、`parent_title`、`item_name` 等来源信息，供最终回答引用。

### 6. 受约束的答案生成

`node_answer_output` 把问题、历史会话与重排后的切片组织进提示词，每条上下文带有标题、章节、来源文件、所属主体、数据来源（向量数据库 / 联网搜索）和置信度。提示词要求：

- 仅依据给定参考资料作答，资料不足时使用固定兜底话术，不编造产品条款或数据；
- 先给简要结论，再给主要内容；涉及产品时补充风险提示与注意事项；
- 不提供个性化买卖建议，不使用“保本无风险”“保证收益”“稳赚不赔”等承诺性表述；涉及收益与风险时提醒产品有风险、历史业绩不代表未来；
- 对实时行情、净值和公告，提醒以官方渠道、正式合同及最新披露文件为准；
- 在回答末尾独占【引用来源】区块，只列实际使用的来源文件，不重复列举；如有来自文档的图片，再列【图片】区块。

流式模式下，LLM 的文本增量经 SSE 推送 `delta` 事件，结束后推送 `final`；非流式模式直接返回完整答案。节点还会从参考资料与 Markdown 文本中提取图片链接，随结果一起返回。

## HTTP API

### 导入服务（默认 `http://127.0.0.1:8000`）

| 方法与路径 | 用途 |
| --- | --- |
| `GET /import.html` | 导入演示页面 |
| `POST /upload` | `multipart/form-data` 上传一个或多个字段名为 `files` 的文件，返回任务 ID 列表 |
| `GET /status/{task_id}` | 查询导入状态、正在执行的节点 |
| `GET /docs` | FastAPI 自动接口文档 |

### 问答服务（默认 `http://127.0.0.1:8001`）

| 方法与路径 | 用途 |
| --- | --- |
| `GET /chat.html` | 问答演示页面 |
| `GET /health` | 健康检查 |
| `POST /query` | 提交 `query`、可选 `session_id` 与 `is_stream` |
| `GET /stream/{session_id}` | 建立 SSE 连接，接收 `progress` / `delta` / `final` / `error` 等事件 |
| `GET /history/{session_id}` | 获取会话历史 |
| `DELETE /history/{session_id}` | 清空会话历史 |
| `GET /docs` | FastAPI 自动接口文档 |

流式查询请求示例：

```json
{
  "query": "这个产品主要投资于哪些资产？",
  "session_id": "可选；首次不传，由服务端创建",
  "is_stream": true
}
```

非流式查询会直接返回答案、处理完成的节点列表和提取出的图片 URL；流式查询则需要将 `POST /query` 返回的 `session_id` 用于订阅 `/stream/{session_id}`。

> 当前服务定位为本地开发与演示：默认没有用户鉴权，CORS 开放，任务状态和 SSE 队列保存在单进程内存中。

## 项目结构

```text
shopkeeper-brain-0615/
├─ api/
│  ├─ file_import_service.py     # 上传、后台导入、进度查询
│  └─ query_service.py           # 问答、SSE、会话历史接口
├─ common/
│  ├─ config/                    # Milvus / MinIO / MCP / 模型配置
│  ├─ prompt/                    # 金融场景提示词模板
│  └─ ...
├─ doc/                          # 示例文档
├─ page/
│  ├─ chat.html                  # 问答演示页
│  └─ import.html                # 导入演示页
├─ processor/
│  ├─ import_processor/          # LangGraph 导入图及各节点
│  └─ query_processor/           # LangGraph 查询图及各节点
├─ test/                         # 手工与集成测试脚本
├─ utils/
│  ├─ clients/                   # Milvus、MinIO、MongoDB 客户端封装
│  ├─ download_model/            # BGE-M3 与重排模型下载脚本
│  ├─ lm/                        # LLM 与向量模型调用封装
│  └─ ...
├─ .env.example                  # 环境变量模板（不含真实密钥）
├─ pyproject.toml
└─ README.md
```

## 快速开始

### 环境要求

- Windows 10/11 x64；`pyproject.toml` 当前限定了 `win32 + AMD64`。Linux 部署需要自行调整平台约束并验证依赖。
- Python 3.12+ 与 [uv](https://docs.astral.sh/uv/)。
- 可访问的 Milvus、MinIO、MongoDB 实例。
- MinerU API Token；OpenAI 兼容的大模型与视觉模型接口（示例配置使用阿里云百炼 DashScope 兼容模式）。
- `BAAI/bge-m3` 与 `BAAI/bge-reranker-large` 本地权重。仓库提供下载脚本，可执行 `uv run python utils/download_model/download_bgem3.py` 与 `uv run python utils/download_model/download_reranker.py`，或自行从 ModelScope 下载后配置路径。
- 可选：百炼 WebSearch MCP。如果暂时不想启用联网搜索，在 `.env` 中保持 `WEB_SEARCH_ENABLE=False` 即可。

### 配置与启动

```powershell
git clone https://github.com/20030308/shopkeeper-brain-0615.git
cd shopkeeper-brain-0615
uv sync
Copy-Item .env.example .env
notepad .env   # 填写模型、MinerU、Milvus、MinIO、MongoDB 等配置
```

`.env.example` 默认以 CPU 运行 BGE-M3 与重排模型；有可用的 NVIDIA GPU 时，可按硬件环境将 `BGE_DEVICE`、`BGE_RERANKER_DEVICE` 改为 `cuda:0` 并开启相应的 FP16 配置。

在仓库根目录打开两个终端，分别启动：

```powershell
# 终端 1：文档导入服务（8000）
uv run python api/file_import_service.py

# 终端 2：问答服务（8001）
uv run python api/query_service.py
```

浏览器访问：

- 导入页面：<http://127.0.0.1:8000/import.html>
- 问答页面：<http://127.0.0.1:8001/chat.html>

### 主要环境变量

| 配置组 | 关键变量 | 说明 |
| --- | --- | --- |
| LLM / VLM | `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`LLM_DEFAULT_MODEL`、`VL_MODEL` | OpenAI 兼容接口配置；默认模型为 `qwen-flash` / `qwen3-vl-flash` |
| MinerU | `MINERU_API_TOKEN`、`MINERU_BASE_URL` | PDF 解析服务 |
| 嵌入模型 | `BGE_M3_PATH`、`BGE_DEVICE`、`BGE_FP16` | 本地 BGE-M3 权重路径与推理设备 |
| 重排模型 | `BGE_RERANKER_LARGE`、`BGE_RERANKER_DEVICE`、`BGE_RERANKER_FP16` | 本地 Cross-Encoder 权重路径与推理设备 |
| Milvus | `MILVUS_URL`、`CHUNKS_COLLECTION`、`ITEM_NAME_COLLECTION` | 向量数据库地址与两个集合名 |
| MinIO | `MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY`、`MINIO_BUCKET_NAME`、`MINIO_IMG_DIR` | 文档图片对象存储 |
| MongoDB | `MONGO_URL`、`MONGO_DB_NAME` | 会话历史存储 |
| 联网搜索 | `MCP_DASHSCOPE_BASE_URL`、`WEB_SEARCH_ENABLE` | 示例模板默认关闭；设为 `True` 后启用 MCP 搜索 |
| 日志 | `LOG_CONSOLE_ENABLE`、`LOG_FILE_ENABLE`、`LOG_FILE_RETENTION` 等 | 控制台与滚动文件日志 |

### 数据集合与调试

- `kb_chunks`：切片内容与元数据，包括 1024 维稠密向量和稀疏向量，用于稠密 + 稀疏混合检索。
- `kb_item_names`：每个文件对应的金融主体及其向量，用于查询阶段确认主体。
- 导入与查询的手工集成脚本位于 `test/`；修改代码后，可先执行 `uv run python -m compileall api common processor utils` 做基础语法检查。

## 相对原始课程项目的主要改造

本项目从 LangGraph RAG 课程脚手架演进为面向金融场景的完整问答应用，主要工作包括：

1. **金融领域提示词与输出规范**：重写主体识别、问题改写与回答生成提示词，加入固定兜底话术、结构化回答、引用来源和金融合规约束。
2. **主体消歧与全库兜底**：实现“确认 / 候选反问 / 全库检索”三级策略；解决无主体问题过去会被直接拒绝或无法进入回答节点的问题，使宏观政策、通用术语类问题也能使用整个知识库。
3. **来源信息贯穿检索链路**：在 RRF、重排合并和回答上下文之间传递 `file_title`、`parent_title`、`item_name`，让模型能够基于真实来源生成引用与风险提示。
4. **联网搜索降级**：百炼 MCP 从强依赖改为可选路径；未启用或调用失败时，重排与回答流程仍可仅凭本地知识库继续运行。
5. **导入稳定性增强**：单张图片理解失败时局部降级；主体名称去除模型输出中的引号与空白；修复异常日志文本含花括号时 loguru 二次抛错导致任务链中断的问题。
6. **文档与配置整理**：补充可直接运行的环境变量模板、项目说明和配置注释，并将日志目录与本地密钥文件排除在版本控制之外。

## 当前限制

- 本地检索与重排依赖较大的模型权重，CPU 推理速度有限；建议在 GPU 环境部署。PDF 导入依赖 MinerU 网络接口与 Token。
- RRF 当前仅融合直接检索与 HyDE 两路结果，且要求两路列表均非空；任一为空时融合节点会报错终止，尚未做空结果兜底。联网结果只参与后续重排。
- 导入任务进度与 SSE 会话队列保存在进程内存中，适合单进程演示，不支持多 worker 间共享，也不具备断线重连后的队列恢复能力。
- 服务暂无鉴权、限流与细粒度访问控制；若需要公网部署，应在网关或应用层补充认证、HTTPS、CORS 白名单与配额控制。
- 合规回答主要依赖提示词约束和模型遵循能力，不能替代金融业务中的确定性规则校验、人工复核与正式法律合规审查。
- 仓库提供若干手工测试脚本，但尚未建立覆盖所有节点与异常路径的自动化测试套件。

## 致谢

项目基于 LangGraph 的多节点图编排方式构建，使用或对接了 FastAPI、BGE-M3、bge-reranker-large、Milvus、MinIO、MongoDB、MinerU、ModelScope 与阿里云百炼等开源项目或服务，相关权利与许可见各自官方说明。
