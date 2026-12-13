"""集中维护跨模块的运行参数。调整此文件后重新启动工作台。

模块职责
    导出检索、PDF、模型、研究工作流和界面共用的阈值。此处定义全局默认值。
"""

# 学术检索。每个来源对每条关键词单独取候选，融合后再应用总上限。
SEARCH_MIN_QUERIES = 1  # 检索计划至少需要的查询词条数。
SEARCH_MAX_QUERIES = 4  # 单个计划的查询词条数上限，也限制每轮补检索的条数。
SEARCH_QUERY_MAX_CHARS = 200  # 单条查询的字符上限，超长时截断。
SEARCH_TOPIC_MAX_CHARS = 1000  # 用户输入研究主题或任务描述的字符上限。
SEARCH_MIN_YEAR = 1600  # 检索计划和界面允许填写的最早年份，含该年。
SEARCH_MAX_YEAR = 2100  # 检索计划和界面允许填写的最晚年份，含该年。
SEARCH_MAX_WORKERS = 2  # 多源检索线程池及 LangGraph 执行器各自的并发上限。
ACADEMIC_SOURCES = ("Semantic Scholar", "OpenAlex", "arXiv")  # 启用的数据源及固定的结果合并顺序。
SEARCH_RESULTS_PER_SOURCE_QUERY = 15  # 每个来源收到一条查询时请求返回的候选论文数上限。
SEARCH_MAX_MERGED_PAPERS: int | None = None  # 去重且排序后的论文数量上限。None 保留全部。
SEARCH_TIMEOUT_SECONDS = 12  # 学术检索 HTTP 客户端的超时设置，单位为秒。
SEMANTIC_SCHOLAR_REQUEST_INTERVAL_SECONDS = 1.1  # 同一批次中两条 Semantic Scholar 查询之间的等待秒数。
ARXIV_REQUEST_INTERVAL_SECONDS = 3.1  # 同一进程内两次 arXiv Atom 请求开始之间的最小间隔，单位为秒。
ARXIV_FEED_MAX_BYTES = 2_097_152  # 单次 arXiv Atom 响应允许读取的最大字节数。
RRF_RANK_CONSTANT = 60  # 倒数排名融合中与名次相加的常数，越大则相邻名次的分差越小。
PROJECT_NAME_MAX_CHARS = 100  # 收藏界面可输入的项目名称字符上限。

# 单篇 PDF 检索与模型证据预算。问答先保留 BM25 排序，再补充均匀采样。
BM25_TOP_K = 16  # 每次 BM25 查询默认最多返回的相关片段数。
BM25_K1 = 1.5  # 控制同一词项重复出现时的加分速度，越大则词频贡献越慢趋于饱和。
BM25_B = 0.75  # 控制片段长度归一化的强度，0 表示不按长度调整。
BM25_IDF_SMOOTHING = 0.5  # 逆文档频率公式的平滑项，用于缓和词项出现频率的极端情况。
ANALYSIS_SECTION_TOP_K = 5  # 单篇分析每个维度从优先章节取出的补充片段数上限。
ANALYSIS_BM25_SUPPLEMENT_TOP_K = 3  # 单篇分析每个维度从全篇 BM25 排名前列补入的片段数上限。
ANALYSIS_MAX_CHUNKS_PER_FIELD = 6  # 单篇分析每个维度合并并去重后保留的片段数上限。
QA_BODY_SAMPLE_TARGET = 16  # 单篇问答从正文均匀补采的目标数量，用于计算采样步长。
QA_MAX_MERGED_CHUNKS = 32  # 单篇问答合并 BM25 与正文采样后，最多送给模型的证据片段数。
QA_OFFLINE_TOP_K = 3  # 单篇问答在模型不可用时，最多展示的 BM25 原文摘录数。
QA_QUESTION_MAX_CHARS = 1000  # 单篇和多篇问答输入框允许的问题字符上限。
EVIDENCE_MAX_CLAIMS = 16  # 一次模型响应允许返回的结构化结论条数上限。
EVIDENCE_MAX_STATEMENT_CHARS = 850  # 单条模型结论的字符上限。
EVIDENCE_MAX_QUOTE_CHARS = 450  # 模型引文和离线摘录各自的字符上限。
EVIDENCE_MIN_QUOTE_MATCH_CHARS = 4  # 引文核验所需的最少非空白字符数，避免极短片段误匹配。

# DeepSeek 的计划与阅读任务各有独立预算。
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"  # 配置未指定模型时使用的 DeepSeek 模型 ID。
PLANNER_TIMEOUT_SECONDS = 15  # 规划模型每次请求的超时设置，单位为秒。
PLANNER_MAX_RETRIES = 1  # 规划请求首次失败后，SDK 对可重试错误追加的尝试次数上限。
PLANNER_MAX_OUTPUT_TOKENS = 600  # 每次规划调用允许模型生成的 token 数上限。
READER_TIMEOUT_SECONDS = 35  # 阅读、分析和问答模型每次请求的超时设置，单位为秒。
READER_MAX_RETRIES = 0  # 阅读模型请求失败后的自动重试次数，0 表示不重试。
READER_MAX_OUTPUT_TOKENS = 2400  # 每次阅读、分析或问答调用允许模型生成的 token 数上限。

# PDF 文件限制、分块和版式判断阈值。
MAX_PDF_MB = 30  # 单份上传或下载的 PDF 大小上限，字节校验按 MiB 换算。
BYTES_PER_MIB = 1024**2  # 1 MiB 对应的字节数，用于将文件大小上限换算为字节。
MAX_PDF_PAGES = 250  # 单份 PDF 允许解析的物理页数上限。
PDF_MAX_TEXT_CHARS = 2_500_000  # 单份 PDF 解析时累计读取的文本字符上限。
PDF_HEADER_SCAN_BYTES = 1024  # 文件开头搜寻 PDF 签名 %PDF- 的字节范围。
PDF_CHUNK_MAX_CHARS = 1400  # 正文段落切分后，单个证据片段的默认字符上限。
PDF_HEADING_MAX_CHARS = 100  # 识别独立章节标题时允许的最大行长，单位为字符。
PDF_COLUMN_GAP_RATIO = 0.035  # 双栏识别时，页面中线两侧容差各占页宽的比例。
PDF_MIN_BLOCKS_PER_COLUMN = 2  # 左右两侧各需达到的最少文本块数，满足后才按双栏排序。
PDF_TITLE_REGION_RATIO = 0.45  # 缺少可用元数据标题时，在首页顶部这一高度比例内寻找标题。
PDF_TITLE_MIN_CHARS = 7  # 首页标题候选文本块的第一行至少需要的字符数。
PDF_TITLE_FONT_RATIO = 0.92  # 多行标题中保留的行，其字号至少要达到该标题块最大字号的这一比例。
PDF_BODY_FONT_WEIGHT_MAX_CHARS = 120  # 估计正文主字号时，单行按字符数计入的最大权重。
PDF_DEFAULT_BODY_FONT_SIZE = 10  # 无字号统计时，章节识别使用的默认正文字号，单位为点。
PDF_PAGE_NUMBER_MARGIN_POINTS = 45  # 页顶和页底纯数字行的跳过范围，分别从页面边缘起算，单位为点。
PDF_HEADING_FONT_DELTA_POINTS = 1.5  # 非粗体行用于辅助判定章节标题时，字号须至少高出正文的点数。
PDF_PREVIEW_MAX_SCALE = 2  # PDF 原页预览可用的最大渲染倍率。
PDF_PREVIEW_MAX_SIDE_PIXELS = 1400  # 计算预览倍率时使用的图像最长边像素上限。

# 多论文阅读与 LangGraph 任务边界。
WORKFLOW_MAX_SUPPLEMENTAL_ROUNDS = 2  # 单个研究任务在初次检索之后最多追加的检索轮数。
DOCUMENT_MAX_SUPPLEMENTAL_ROUNDS = 1  # 功能页只在已批准的论文中补证。
DOCUMENT_SUPPLEMENT_TOP_K = 24
WORKFLOW_MAX_SELECTED_PAPERS = 6  # 工作流的多论文对照路线一次审批最多允许纳入的论文数。
WORKFLOW_TARGET_CANDIDATES = 8  # 纯检索路线期望找到的最少候选量，低于此数会标记覆盖缺口。
WORKFLOW_TOPIC_COVERAGE_MIN_RATIO = 0.5  # 子主题词项在单篇候选标题与摘要中达到的最低命中比例。
WORKFLOW_MAX_CANDIDATES = 30  # 工作流合并候选后保留的论文总数上限，含上传论文。
WORKFLOW_NODE_MAX_ATTEMPTS = 2  # 配置重试的 LangGraph 节点最多执行的次数，包含首次尝试。
WORKFLOW_RECURSION_LIMIT = 60  # 单次 LangGraph 调用允许的最大执行步数。
WORKFLOW_MAX_OUTLINE_CHARS = 4000  # 生成、编辑和审批研究大纲时允许的最大字符数。
COMPARISON_MIN_PAPERS = 2  # 生成多论文对照所需的最少独立论文数。
COMPARISON_MAX_PAPERS = WORKFLOW_MAX_SELECTED_PAPERS  # 多论文上传上限，与工作流审批上限保持一致。
MULTI_PAPER_CONTEXT_PER_PAPER = 4  # 对照分析每篇每个维度的证据上限，也是跨论文问答每篇的证据上限。
HYBRID_DENSE_TOP_K = 20  # 混合检索中，Chroma 向量召回返回的候选片段数上限。
HYBRID_RERANK_TOP_K = 12  # RRF 融合榜单中交给 BGE 重新排序的前几条，其余维持原顺序。
EMBEDDING_BATCH_SIZE = 16  # BGE-M3 编码及 Chroma 检查和补写向量时的分批大小。
RERANK_BATCH_SIZE = 8  # BGE 重排模型每批处理的查询与片段配对数。
RERANK_MAX_TOKENS = 512  # BGE 重排模型单个查询与片段组合的输入 token 上限。

# 研究对话的历史可完整回看，送入单次任务的上下文另设预算。
CHAT_CONTEXT_TURNS = 3
CHAT_CONTEXT_ITEM_CHARS = 150
CHAT_PREFERENCE_MAX_CHARS = 180
CHAT_CONTEXT_SEPARATOR = "\n〔研究对话背景〕\n"  # 区分本轮指令和供参考的历史，避免规则规划器把偏好当检索词。

SMART_CHAT_VISIBLE_TURNS = 6  # 默认展示最近六轮，完整历史仍可展开。
SMART_CHAT_HISTORY_CHARS = 700  # 普通回答与意图判断每条历史消息的字符预算。
SMART_CHAT_MAX_OUTPUT_TOKENS = 1800
