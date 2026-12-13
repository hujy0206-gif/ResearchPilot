"""构建 F01 检索、F02 单篇阅读、F03 多篇对照和独立研究任务共用的 LangGraph 图。

F01 和独立研究任务先审批计划，再根据模式及附件数量分流。
F02、F03 从已选论文开始，确认文档操作后可在原论文范围内补证。
各节点返回状态更新，由图合并到当前任务。
"""

from collections.abc import Callable 
import operator  
from typing import Annotated, TypedDict 

import httpx 
from langgraph.graph import END, START, StateGraph 
from langgraph.types import RetryPolicy, Send, interrupt 

from backend.agent.nodes.document_task import approve_documents, execute_documents, plan_documents, review_documents
from backend.agent.nodes.evaluator import evidence_gaps, search_gaps, uncovered_subtopics 
from backend.agent.nodes.search import demo_search, search_papers 
from backend.agent.nodes.workflow_planner import WorkflowPlan, plan_workflow 
from backend.agent.routing import route_approved_plan, supplemental_queries 

from backend.agent.search_plan import SearchPlan 
from backend.core import constants
from backend.database.paper import Paper
from backend.ingestion.pdf_parser import PDFReadError, parse_pdf 
from backend.retrieval.fusion import fuse
from backend.tools.comparison import DIMENSIONS, Study, analyze_study, comparison_row 
from backend.tools.paper_documents import PaperDocuments

class ResearchState(TypedDict, total=False):
    """LangGraph 在单个研究任务中流转和保存的状态。
        total=False 允许节点按执行阶段逐步填充字段。执行数据只用于恢复同一个任务。
    """

    feature: str  # 标识任务来自 F01、F02、F03，还是独立研究工作流，供入口路由和恢复使用。
    action: str  # 文档任务的动作，决定生成分析还是回答问题。
    demo: bool  # 启用离线演示数据，跳过在线规划和论文检索。
    
    topic: str  # 用户最初输入的研究主题。
    mode: str  # 用户初选模式。正式执行按审批后的 plan["mode"]。
    
    document_plan: dict  # 文档任务待确认的操作及取证步骤。
    document_round: int  # 已执行的文档补证轮数，首轮阅读不计入。
    document_needs_evidence: bool  # 当前结果仍有证据缺口，供路由判断是否继续补证。
    document_tool_runs: list[str]  # 按执行顺序记录文档工具的操作名，每次补证也追加一条。
   
    reading: dict  # 单篇分析或问答保存的结论、逐字引文及提示。
    reading_sources: dict  # 从引文所属语料 ID 找到论文元数据和 PDF 附件，供前端定位。

    attachments: list[dict]  # 用户上传的论文记录与本地 PDF 键。

    plan: dict  # 可编辑的研究计划，批准后保存审批版本。
    planner_notice: str | None  # 规划时的提示，例如使用了本地回退。

    cancelled: bool  # 用户是否取消任务。
    round: int  # 已追加的补搜轮数，首轮检索不计入。

    pending_queries: list[str]  # 接下来应执行的查询词。
    searched_queries: list[str]  # 已登记执行的查询，用于避免重复补搜。
    missing_queries: list[str]  # 没有命中或覆盖不足的查询和子主题。

    query_results: Annotated[list[dict], operator.add]  # 各查询的命中和错误按列表追加，供跨轮合并与覆盖检查。

    candidates: list[dict]  # 多轮结果合并后的候选论文。

    evidence: list[dict]  # 已纳入论文的结构化分析和原文证据。

    search_notes: list[str]  # 搜索阶段发现的覆盖缺口。
    evidence_notes: list[str]  # 分析阶段发现的证据缺口。

    selected: list[dict]  # 用户审批后纳入分析的论文。
    outline: str  # 用户最终确认的研究大纲。
    status: str  # 对界面展示的运行、完成或取消状态。


def load_study(item: dict, documents: PaperDocuments, fetch_pdf: bool = False) -> Study:
    """加载已绑定的本地 PDF；没有绑定文件且允许下载时尝试 arXiv 全文。
    读取或解析出现下方捕获的异常时返回论文元数据和回退提示；没有可取用的全文时返回元数据。

    参数
        item：论文元数据与可选 PDF 键的字典。
        documents：本地附件。
        fetch_pdf：是否尝试取用 arXiv 开放全文。
    返回
        Study 对象，包含可读全文或可用于回退的摘要及提示。
    """
    
    # 状态中的论文是普通字典，还原为 Paper 对象后交给下游。
    paper = Paper.model_validate(item["paper"])
    
    # PDF 键用来定位已上传或已保存的本地文件，记录未绑定文件时为空。
    key = item.get("pdf_key")
   
    try:
        if key:
            # 已绑定文件优先。读出字节后解析章节、表格和带页码的片段。
            parsed = parse_pdf(documents.read(key), paper.title)
            return Study(paper, parsed, key)
        
        if fetch_pdf:
            # 允许下载时尝试 arXiv 来源，找不到可用全文时可返回空值。
            parsed = documents.fetch_arxiv(paper)
            if parsed:
                # 下载后的文件已按内容 ID 保存，后续可凭该 ID 打开引用的原页。
                return Study(paper, parsed, parsed.paper_id)
   
    except (PDFReadError, OSError, httpx.HTTPError, ValueError):
        return Study(paper, notice="全文读取失败，已回退到可用的摘要。")
    return Study(paper)


def _outline(plan: dict) -> str:
    """通过后端的plan数据结构生成供用户审批的分析/综述大纲草案。
    """

    heading = "多论文对照" if plan["mode"] == "compare" else "论文精读"
  
    lines = [f"## {heading}", plan["objective"]]
   
    if plan["subtopics"]:
        # 列表前的 * 会把生成的每条子主题展开为单独一行。
        lines.extend(["### 研究子主题", *[f"- {topic}" for topic in plan["subtopics"]]])
    # DIMENSIONS 的每项包含展示名、查询词和优先章节。这里只使用展示名。
    lines.extend(["### 分析维度", *[f"- {label}" for label, _, _ in DIMENSIONS.values()]])
    return "\n".join(lines)[:constants.WORKFLOW_MAX_OUTLINE_CHARS]


def _candidate_rows(state: ResearchState) -> list[dict]:
    """把多次查询各自返回的论文，整理成一份供工作流使用的候选论文列表。
    按查询排名融合候选，并保留用户上传文件的优先级。
    返回由附件记录和在线候选组成的列表；是否截断取决于功能入口。
    """
    
    # 批准范围内的论文附件。
    attachments = state.get("attachments", [])

    # 遍历各轮各查询的论文列表，每个榜单的名次从 1 开始。名次越靠前，贡献分越高。
    papers = fuse([
        (Paper.model_validate(paper), 1 / (constants.RRF_RANK_CONSTANT + rank))
        for result in state.get("query_results", [])
        for rank, paper in enumerate(result["papers"], start=1)
    ])
    # 附件排在融合结果前。F01 保留本次合并的全部候选，独立研究工作流按配置截断。
    limit = None if state.get("feature") == "f01" else constants.WORKFLOW_MAX_CANDIDATES
    return [*attachments, *({"paper": p.model_dump(mode="json")} for p in papers)][:limit]


def build_graph(
    checkpointer, documents: PaperDocuments, search: Callable = search_papers,
    planner: Callable = plan_workflow, analyze: Callable = analyze_study,
):
    """编译任务图。入口决定审批步骤，检索补搜和文档补证分别使用各自的轮数上限。

    参数
        checkpointer：LangGraph 检查点保存器，可传 None。
        documents：本地附件。
        search：可替换的学术检索函数。
        planner：可替换的任务规划函数。
        analyze：可替换的单篇研究分析函数。

    返回
        编译好的 LangGraph。配置检查点保存器后，可用原 thread_id 恢复已保存的任务。
    """

    
    def plan(state: ResearchState) -> dict:
        """读取state，返回相关状态字典(初始研究计划、提示、候选及轮数更新)。
        """
        
        # 离线
        if state.get("demo"):
            proposal = WorkflowPlan(mode="search", objective=state["topic"], queries=["multimodal research papers"])
            notice = None
        else:
            #生成初始研究计划，planner将topic拆解为子主题
            proposal, notice = planner(state["topic"], state["mode"], len(state.get("attachments", [])))
        
        # 保存初版计划及提示。初始候选只有用户附件，补搜轮数从 0 开始。
        return {"plan": proposal.model_dump(mode="json"), 
                "planner_notice": notice,
                "candidates": state.get("attachments", []), 
                "round": 0, 
                "status": "running"}


    def approve_plan(state: ResearchState) -> dict:
        """将可编辑的草稿计划交给用户，用户执行人工确认，或者取消。恢复后重新验证计划。返回编辑计划和接下来应查询的查询词
            已批准计划与查询列表，或取消标记。调用 interrupt 可暂停任务。
        """
       
        # 第一次执行时暂停，字典会交给审批页面。恢复时，当前节点重跑，interrupt 返回用户决定。
        decision = interrupt({"step": "plan", 
                              "plan": state["plan"], 
                              "notice": state.get("planner_notice")})
        
        if not decision.get("approved"):
            return {"cancelled": True}
        
        # 用户可以改计划，进入路由前再次用 Pydantic 校验。
        approved = WorkflowPlan.model_validate(decision["plan"]).model_dump(mode="json")
        if state.get("feature") == "f01" and approved["mode"] != "search":
            raise ValueError("F01 仅接受论文检索路线。")
       
        # 用批准版覆盖草稿，把其中的查询设为下一批待执行查询。
        return {"plan": approved, 
                "pending_queries": approved["queries"]}


    def dispatch_search(state: ResearchState) -> dict:
        """将本轮查询登记到历史查询，重试时不会重新规划或重新要求同一份计划审批。
        返回追加本轮查询后的历史列表更新。
        """
        queries = state.get("pending_queries", [])
        # 保留历史查询并追加本轮查询；后续补搜会用此列表过滤已执行的词。
        return {"searched_queries": [*state.get("searched_queries", []), *queries]}


    def send_queries(state: ResearchState) -> list[Send]:
        """为本轮计划查询列表中的每条查询创建一个 Send指令列表，使各查询可独立调度。数据源调用由检索函数负责。
        """
        # 每个 Send 指明目标节点与该次调用的输入。多条查询各得到一次独立调用。
        return [Send("search_query", 
                     {"query": query, 
                      "plan": state["plan"], 
                      "demo": state.get("demo", False)})
                for query in state["pending_queries"]]


    def search_query(job: dict) -> dict:
        """按批准的年份执行一条查询。      返回供并发 reducer 追加的单条查询结果。
        参数job：当前查询词、已批准年份和演示开关。
  
        """
        # job 来自 Send。它负责一条查询，年份沿用批准的研究计划。
        query = job["query"]
        window = SearchPlan(queries=[query], start_year=job["plan"].get("start_year"),
                            end_year=job["plan"].get("end_year"))
        result = (demo_search if job.get("demo") else search)(window)
        # 返回单元素列表。ResearchState 上的合并规则会将各查询结果拼接起来。
        return {"query_results": [{"query": query, **result.model_dump(mode="json")}]}


    def review_search(state: ResearchState) -> dict:
        """检查当前检索结果的覆盖度并准备补检索。返回合并候选、缺口和下一轮查询的增量字段。
        """
        # 先汇总历史搜索结果，再用合并后的候选判断数量和主题覆盖。
        candidates = _candidate_rows(state)
        if state.get("demo"):
            return {"candidates": candidates, 
                    "search_notes": [], 
                    "missing_queries": [], 
                    "pending_queries": []}
        notes = search_gaps(state, candidates)
        # 补搜输入包括零结果的查询和在候选论文里未覆盖的子主题。
        missing = [
            *[result["query"] for result in state["query_results"] if not result["papers"]],
            *uncovered_subtopics(state["plan"]["subtopics"], candidates),
        ]
        # 有缺口时生成新查询。路由会根据待执行列表是否为空决定要不要补搜。
        proposed = supplemental_queries({**state, "missing_queries": missing}) if notes else []
        return {"candidates": candidates, 
                "search_notes": notes, 
                "missing_queries": missing,
                "pending_queries": proposed}


    def after_search(state: ResearchState) -> str:
        """查询之后的下一个结点。(补检索、审批论文或结束的节点名称)
        优先处理待补搜的查询。无需补搜时，只有阅读或对照模式且存在候选才进入论文审批。    
        """
        # 这是条件边使用的函数，返回值是下一个节点的注册名称。
        if state["pending_queries"]:
            return "expand_search"
        # 纯检索只交付候选元数据。精读或对照找到候选后再进入论文审批。
        return "finish" if state["plan"]["mode"] == "search" or not state["candidates"] else "approve_papers"


    def expand_search(state: ResearchState) -> dict:
        """记录补检索轮数，返回增加一次后的轮数字段。确保反思不能形成无界循环。
        """
        # 进入补搜分支时才增加计数。是否允许补搜由 supplemental_queries 结合轮数决定。
        return {"round": state.get("round", 0) + 1}


    def approve_papers(state: ResearchState) -> dict:
        """审批论文和大纲，处理附件替换，并拒绝未知候选。
        返回经确认的论文与大纲，或取消标记。调用 interrupt 可暂停任务。
        """
        
        mode, candidates = state["plan"]["mode"], state["candidates"]
        # 第二个审批点。界面收到候选、上次选中的论文 ID 和已填大纲或草案。
        
        decision = interrupt({"step": "papers", 
                              "mode": mode, 
                              "candidates": candidates,
                              "previous_ids": [item["paper"]["paper_id"] for item in state.get("selected", [])],
                              "outline": state.get("outline") or _outline(state["plan"])})
        
        if not decision.get("approved"):
            return {"cancelled": True}
        
        # 以论文 ID 为键建索引，确保接下来只接受候选列表中的论文。
        indexed = {item["paper"]["paper_id"]: item for item in candidates}
        
        # 利用字典键唯一的特性去重，同时保留用户选择的顺序。
        ids = list(dict.fromkeys(decision.get("ids", [])))
       
        # 精读最多选一篇。对照有至少两篇候选时要求选两篇或更多。
        maximum = 1 if mode == "read" else constants.WORKFLOW_MAX_SELECTED_PAPERS
        minimum = constants.COMPARISON_MIN_PAPERS if mode == "compare" and len(candidates) >= 2 else 1
       
        # 清理大纲首尾空白，然后分别验证所选论文与大纲。
        outline = str(decision.get("outline", "")).strip()
        if not minimum <= len(ids) <= maximum or any(key not in indexed for key in ids):
            raise ValueError("审批论文列表不满足当前任务的数量或范围。")
        if not outline or len(outline) > constants.WORKFLOW_MAX_OUTLINE_CHARS:
            raise ValueError("请提供有效的研究大纲。")
        
        # 复制原候选。审批时绑定了新的 PDF 键，就用它覆盖原记录的 pdf_key。
        selected = [{**indexed[key], **({"pdf_key": decision["pdfs"][key]}
                     if key in decision.get("pdfs", {}) else {})} for key in ids]
        return {"selected": selected, "outline": outline}


    def analyze_selected(state: ResearchState) -> dict:
        """读取用户批准的论文记录，选用本地 PDF、arXiv 开放全文或摘要，
        生成结构化对照行及各维度的证据。
        """
        rows = []
        # 按用户批准的顺序逐篇处理。每篇先加载材料，再分析并转换成可持久化的字典。
        for item in state["selected"]:
            study = load_study(item, documents, fetch_pdf=True)
            rows.append(comparison_row(study, analyze(study)))
        return {"evidence": rows}


    def evaluate(state: ResearchState) -> dict:
        """在证据缺口明显且存在检索空间时请求补搜(检索)。
        返回证据缺口提示和仍可执行的补检索查询。
        """
        rows = state["evidence"]
        # 汇总所有分析缺口，例如摘要范围或某个维度缺少证据。
       
        notes = evidence_gaps(rows)
        # 输出缺口和自动补搜是两件事。这里只为非上传论文的摘要或指标缺口尝试补搜。
        
        weak = any(
            not row["paper"]["paper_id"].startswith("upload:")
            and (row["scope"] == "摘要" or not row["claims"]["metric"])
            for row in rows
        )
        # 补搜继续沿用已批准的研究计划和已搜索记录，受到同一个轮数上限约束。
        proposed = supplemental_queries(state) if weak else []
        return {"evidence_notes": notes, "pending_queries": proposed}


    def finish(state: ResearchState) -> dict:
        """生成明确的完成状态，保留有限证据及命中信息。
        返回completed 或 cancelled 的状态增量。
        """
        # 只更新结束状态，前面各节点写入的论文和证据供界面继续读取。
        return {"status": "cancelled" if state.get("cancelled") else "completed"}

    # 仅处理传播到节点外的网络或超时异常。max_attempts 包含第一次执行。
    retry = RetryPolicy(max_attempts=constants.WORKFLOW_NODE_MAX_ATTEMPTS,
                        retry_on=(httpx.RequestError, TimeoutError, ConnectionError))
   
    # 注册检索与文档路径的节点。查询、分析和读文档节点可重试暂态故障。
    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan)
    graph.add_node("approve_plan", approve_plan)
    graph.add_node("dispatch_search", dispatch_search)
    graph.add_node("search_query", search_query, retry_policy=retry)
    graph.add_node("review_search", review_search)
    graph.add_node("expand_search", expand_search)
    graph.add_node("approve_papers", approve_papers)
    graph.add_node("analyze_selected", analyze_selected, retry_policy=retry)
    graph.add_node("evaluate", evaluate)
    graph.add_node("plan_documents", plan_documents)
    graph.add_node("approve_documents", approve_documents)
    graph.add_node("execute_documents", lambda state: execute_documents(state, documents, load_study),
                   retry_policy=retry)
    graph.add_node("review_documents", review_documents)
    graph.add_node("expand_documents", lambda state: {"document_round": state["document_round"] + 1})
    graph.add_node("finish", finish)

    # F02/F03 从已选文档开始，批准后运行工具，必要时在原范围内补证。
    graph.add_conditional_edges(START, lambda state: "plan_documents" if state.get("feature") in {"f02", "f03"}
                                else "plan", ["plan_documents", "plan"])
    graph.add_edge("plan_documents", "approve_documents")
    graph.add_conditional_edges("approve_documents", lambda state: "finish" if state.get("cancelled")
                                else "execute_documents", ["finish", "execute_documents"])
    graph.add_edge("execute_documents", "review_documents")
    graph.add_conditional_edges("review_documents", lambda state: "expand_documents" if (
        state["document_needs_evidence"] and state["document_round"] < constants.DOCUMENT_MAX_SUPPLEMENTAL_ROUNDS
    ) else "finish", ["expand_documents", "finish"])
    graph.add_edge("expand_documents", "execute_documents")

    # F01 和独立研究工作流先审批检索计划，再根据附件和任务路线分流。
    graph.add_edge("plan", "approve_plan")
    # 审批结果和附件数量决定结束、直接审批论文，或先搜索。
    graph.add_conditional_edges("approve_plan", route_approved_plan,
                                ["finish", "approve_papers", "dispatch_search"])
    graph.add_conditional_edges("dispatch_search", send_queries, ["search_query"])  # 按查询分发任务。
    graph.add_edge("search_query", "review_search")  # 汇总本批搜索结果并检查覆盖。
    graph.add_conditional_edges("review_search", after_search, ["expand_search", "finish", "approve_papers"])
    graph.add_edge("expand_search", "dispatch_search")  # 补搜一轮后回到统一查询入口。
    # 论文审批通过后才分析，取消时直接结束。
    graph.add_conditional_edges("approve_papers", lambda state: "finish" if state.get("cancelled")
                                else "analyze_selected", ["finish", "analyze_selected"])
    graph.add_edge("analyze_selected", "evaluate")  # 分析完成后检查证据。
    # 有新查询时进入补搜，空列表时结束并保留当前结果。
    graph.add_conditional_edges("evaluate", lambda state: "expand_search" if state["pending_queries"]
                                else "finish", ["expand_search", "finish"])
    graph.add_edge("finish", END)  # finish 是业务节点，END 是框架的终点标记。
    # 将构建器编译成可执行的图。传入 checkpoint.py 提供的保存器后可按任务继续执行。
    return graph.compile(checkpointer=checkpointer)
