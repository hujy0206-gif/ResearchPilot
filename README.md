# ResearchPilot

ResearchPilot 是一个在本机运行的学术论文研究工作台。输入研究问题，可以检索三个学术数据源、筛选论文并按项目收藏。上传 PDF 后，可以针对单篇论文提问，也可以比较多篇论文的实验设置和结果。回答中的引文可用于核对原文，有全文时可跳转到对应的 PDF 物理页。

## 可以用它做什么

| 工作台入口 | 你可以完成的操作 |
| --- | --- |
| 智能对话 | 直接聊天，在输入框内上传 PDF。默认自动选择普通回答、论文检索、论文对照或 PDF 问答，也能手动切换模式。 |
| 研究对话 | 在侧栏创建或选择项目，在同一条对话中检索、精读、追问、比较或发起工作流。刷新后可继续审批。 |
| 论文检索 | 检查并编辑检索词、年份和子主题，批准后三源检索 Semantic Scholar、OpenAlex 和 arXiv。按年份或来源筛选去重结果，选择论文、填写项目名并点击「确认收藏」。 |
| 研究项目 | 按项目查看 SQLite 中的收藏，以及管理本地 PDF。 |
| 论文阅读 | 上传一篇带文本层的 PDF，浏览摘要、章节和表格。批准分析或问答任务后，查看研究问题、方法、实验、结论及原文证据。 |
| 多论文对照 | 上传 2–6 篇 PDF，比较方法、创新、数据集、指标、结果与局限。也可以针对选定论文提出同一个问题。 |
| 研究工作流 | 从目标出发，审批研究计划及适用的选文和大纲。系统按证据缺口有限补搜，任务可凭 ID 恢复。 |

## 快速开始

在仓库根目录执行以下命令。项目开发环境使用 Python 3.13。安装依赖后即可运行离线演示，DeepSeek 密钥和本地 BGE 权重均可稍后配置。

~~~bash
conda create -n researchpilot python=3.13 -y
conda activate researchpilot
python -m pip install -r requirements.txt
python -m streamlit run frontend/app.py --server.address 127.0.0.1
~~~

打开 [本地工作台](http://127.0.0.1:8501)。第一次使用可以前往「论文检索」，勾选「离线演示（虚构论文）」，点击「生成检索计划」，再点击「检索论文」。从结果中选一篇收藏，切换到「研究项目」即可验证保存结果。

## 从智能对话开始

打开[本地工作台](http://127.0.0.1:8501)，从侧栏进入「智能对话」。默认「自动」模式会结合当前请求、近期问答和本轮选定的论文，选择一种工具或直接回答。你也可以手动切换到「论文检索」「论文对照」或「PDF 问答」。检索、阅读与对照会显示计划供确认。PDF 问答支持一篇或多篇论文，对照至少需要两篇不同的 PDF。

点击输入框的加号可以上传 PDF。已经读过的 PDF 可从「复用已读 PDF」重新加入本轮。页面默认显示最近六轮，侧栏可以展开更早的对话。历史及附件存放在收藏库同级的 `smart_chat/`，使用独立的对话历史。设置 DeepSeek 后可进行普通问答及模型辅助选工具，模型将收到当前请求及有长度限制的近期消息。未配置密钥时，工具选择会用本地规则，论文工具仍按原有配置运行。

| 模块 | 用途 |
| --- | --- |
| [`frontend/pages/smart_chat.py`](frontend/pages/smart_chat.py) | `show_smart_chat` 渲染历史和输入框，`_submit` 将本轮交给普通回答或原研究工具。 |
| [`backend/agent/smart_chat.py`](backend/agent/smart_chat.py) | `choose_route` 选择工具，`general_reply` 生成普通回答，`recent_messages` 约束发送给模型的历史。 |
| [`tests/test_smart_chat.py`](tests/test_smart_chat.py) | 以临时库和模拟模型验证路由、历史、手动选择及输入框上传。可单独运行 `python -m unittest tests.test_smart_chat -v`。 |

## 从研究对话开始

打开侧栏的「研究对话」或直接访问[本地对话页](http://127.0.0.1:8501/chat)。例如，你可以创建一个「太阳能实验」项目，选择「单篇精读」，上传 PDF 并发送“这项实验如何设计？”。批准阅读后，选择「单篇追问」，沿用选中的论文，再问“对照组的效率是多少？”。答案会列出能核验的原句和页码，缺少证据时会说明。检索得到的候选会进入该项目的材料列表，之后可选择两篇进行对比。

每个项目有一条持久对话。默认带入最近三条有结果的回合，每条仅取简短问题和结果，并受总字数限制；可关闭「结合本项目最近对话」开始新话题。项目历史、候选和附件选择按项目分隔。「跨项目研究偏好」由你主动保存，清空后保存即可移除。在线规划或问答可能将当前请求、纳入的背景和偏好发送给已配置的模型。适合本机单人使用，项目切换不提供账户级访问控制。

| 对话模块 | 主要入口与职责 |
| --- | --- |
| [frontend/pages/research_chat.py](frontend/pages/research_chat.py) | `show_chat` 接收问题与所选论文，调用已有任务图审批；`result_text` 将图结果整理成回答、引文和可复用材料。 |
| [backend/database/chat_memory.py](backend/database/chat_memory.py) | `ChatMemory` 通过 SQLite 管理项目回合与材料，`topic` 生成有长度限制的背景，`preference` 通过 LangGraph SqliteStore 读写本机偏好。 |
| [tests/test_chat.py](tests/test_chat.py) | `ChatTests` 使用临时数据库、合成 PDF 和 Streamlit 页面验证审批恢复、追问与项目隔离。单独运行 `python -m unittest tests.test_chat -v`。 |

## 配置模型和数据源

将 [`.env.example`](.env.example) 复制为项目根目录的 `.env`，按需填写以下配置。

| 配置项 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL` | 用于计划生成、论文分析与问答。默认模型为 `deepseek-flash`。两个字段均优先使用项目文件中的非空值，再读取进程环境。 |
| `OPENALEX_API_KEY`、`SEMANTIC_SCHOLAR_API_KEY` | 为相应数据源配置凭据。服务限流或部分请求失败时，界面会报告问题并保留其他成功结果。 |
| `RESEARCHPILOT_DB` | 收藏数据库路径，默认 `data/library.sqlite3`。任务检查点、附件和向量索引使用同一父目录。 |
| `RESEARCHPILOT_MODELS_DIR` | 指定本地 BGE 模型根目录。默认位于当前 Python 环境的 `models/`。 |

需要跨论文语义检索和重排时，在已激活的环境中运行 `python -m backend.retrieval.download_models`，下载 BGE-M3 和 bge-reranker-v2-m3。没有本地权重时仍可使用 BM25。向量编码使用 CPU，重排器可在 PyTorch 检测到可用 CUDA 时使用 GPU。

## 实现与使用边界

- **工作流**使用 Streamlit、LangGraph、Pydantic 和 LangChain 的 DeepSeek 集成。人工审批通过中断实现，SQLite 检查点保存可恢复的任务状态。
- **证据检索**使用 PyMuPDF 提取正文和表格。单篇问答使用 BM25 和正文采样。跨论文问答组合 BM25、BGE-M3 与 Chroma，使用倒数排名融合（RRF）合并候选，再进行重排。
- **文件与隐私**。阅读任务使用的 PDF 和向量索引保存在本机。在线论文检索会发送检索词；启用 DeepSeek 后，规划会发送研究目标，分析或问答会发送任务及候选文字片段。
- **结果核对**。应用校验引用的片段 ID 和逐字引文，模型对引文的解释仍值得回看原页。每份 PDF 默认最多 30 MiB、250 页。扫描页需要先做 OCR，复杂表格可通过原页预览核对。只有摘要的条目以摘要作为证据。

## 前端布局与主题

研究工作台集中显示检索、收藏、阅读、对照和工作流。研究对话在页首显示当前项目，并把操作类型、上下文、项目论文和 PDF 上传归到「本轮设置」。对话输入位于页面底部。

| 前端文件 | 用途 |
| --- | --- |
| [`.streamlit/config.toml`](.streamlit/config.toml) | Streamlit 主题配置，统一页面、侧栏、表单控件和主操作色。 |
| [`frontend/components/workspace_ui.py`](frontend/components/workspace_ui.py) | `apply_workspace_style` 加载样式，`show_banner` 渲染页面标题与当前项目。 |
| [`frontend/components/workspace.css`](frontend/components/workspace.css) | 定义标题区、标签页、表单、对话和窄屏间距。 |

## 开发与文档

~~~bash
python -m unittest discover -s tests -v
~~~

- [运行参数](backend/core/constants.py)集中定义召回数量、证据预算、模型超时、上传限制和补检索轮数。


