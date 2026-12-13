"""F02 和 F03 的受限任务计划、阅读工具及证据反思。

模块职责
    输入已审批的 F02/F03 任务数据，输出可保存的分析行、原文引文和补证信号。
"""

from dataclasses import asdict

from langgraph.types import interrupt

from backend.core import constants
from backend.ingestion.chunker import PaperChunk
from backend.tools.comparison import DIMENSIONS, analyze_study, answer_studies, comparison_row
from backend.tools.pdf_tools import ANALYSIS_FIELDS, EvidenceClaim, ReadingResult, analyze_paper, answer_paper

FEATURE_ACTION_LABELS = {
    "single_analysis": "单篇论文分析",
    "single_question": "单篇论文问答",
    "multi_analysis": "多论文对照",
    "multi_question": "跨论文问答",
}


def plan_documents(state: dict) -> dict:
    """新任务开始执行时，从已选材料和动作生成最小计划，固定本次许可的论文范围。

    参数
        state：含功能入口、任务动作、目标和选定论文的图状态。
    返回
        下一步计划、初始补证轮数及运行状态。
    """
    attachments = state.get("attachments", [])
    single = state["feature"] == "f02"  # 判断是单篇论文还是多篇论文对照
   
    # 最少和最多附件论文数
    minimum = 1 if single else constants.COMPARISON_MIN_PAPERS
    maximum = 1 if single else constants.COMPARISON_MAX_PAPERS
    
    # 按论文 ID 检查审批范围，重复选择同一篇不能凑足对照篇数。
    ids = {item["paper"]["paper_id"] for item in attachments}
    if len(ids) != len(attachments) or not minimum <= len(ids) <= maximum:
        raise ValueError("选定的论文数量不满足任务要求。")
    
    if state["action"] not in {"analyze", "answer"} or not state["topic"].strip():
        raise ValueError("需要有效的分析任务或问题。")
   
    action = ("single_" if single else "multi_") + ("question" if state["action"] == "answer" else "analysis")
    
    dimensions = ANALYSIS_FIELDS if single else DIMENSIONS
    
    steps = ["按问题召回原文或摘要", "核验引文"] if state["action"] == "answer" else [
        f"查找{value[0]}的证据" for value in dimensions.values()
    ]
    return {"document_plan": 
            {"operation": action, "steps": steps},
            "document_round": 0, 
            "status": "running"}


def approve_documents(state: dict) -> dict:
    """
    参数
        state：待批准的阅读计划与论文范围。
    返回是否取消的状态增量。调用 interrupt 时等待人工回应。
    """
    # 批准当前问题或分析目标与论文清单后，才允许调用分析与问答工具。

    #interrupt，暂停工作流，等待外部输入
    decision = interrupt({
        "step": "document_plan", 
        "topic": state["topic"], 
        "plan": state["document_plan"],
        "titles": [item["paper"]["title"] for item in state["attachments"]],
    })
    return {"cancelled": not decision.get("approved")}


def load_reading(result: dict) -> ReadingResult:
    """把 SQLite 中的result还原成ReadiingResult对象。

    参数result：检查点中序列化的引文、片段和提示。
    """
    claims = tuple(EvidenceClaim(row["category"], row["statement"], row["quote"], PaperChunk(**row["chunk"]))
                   for row in result["claims"])
    return ReadingResult(claims, result.get("notice"))


def execute_documents(state: dict, documents, load_study) -> dict:
    """读取已批准的操作，加载选定的论文，调用对应工具，再返回本轮需要更新的工作流状态。
    参数
        state：已批准的文档计划、材料和重试轮数。
        documents：附件服务。
        load_study：将候选记录转换为 Study 的加载函数。

    返回
        对照行或问答结果、引文来源映射及工具调用记录。
    """
    operation = state["document_plan"]["operation"]
    studies = [load_study(item, documents) for item in state["attachments"]]
    supplement = state["document_round"] > 0 # 判断是首轮还是追加分析
    data = {"document_tool_runs": [*state.get("document_tool_runs", []), operation]}
    if operation == "multi_analysis":
        # 用论文 ID 对齐上一轮的对照结果，已填满所有维度的论文可以跳过补证。
        previous = {row["paper"]["paper_id"]: row for row in state.get("evidence", [])}
        rows = []
        for study in studies:
            old = previous.get(study.paper.paper_id)
            if old and all(old["claims"].values()):
                rows.append(old)
                continue
            new = comparison_row(study, analyze_study(study, supplement=supplement))
            # 逐篇分析结论和引文
            # 保留上一轮已有引文的维度，只用本轮结果补空项。
            if old:
                for key, claims in old["claims"].items():
                    if claims:
                        new["claims"][key] = claims
            rows.append(new)
        return {**data, "evidence": rows}
    if operation == "single_analysis":
        result = analyze_paper(studies[0].corpus(), supplement=supplement)#第一篇论文的分析结论和引文
    elif operation == "single_question":
        result = answer_paper(studies[0].corpus(), state["topic"], supplement=supplement)
     # 用第一篇论文回答 state["topic"] 中的问题，并给出引文
    else:
        result = answer_studies(studies, state["topic"], documents.root.parent / "chroma", supplement=supplement)
    
    old_result = state.get("reading")
    claims = [asdict(claim) for claim in result.claims]
    notice = result.notice
    
    if old_result:
        old_claims = old_result["claims"]
        if state["action"] == "analyze":
            existing_categories = {claim["category"] for claim in old_claims}
            claims = [*old_claims, *(claim for claim in claims if claim["category"] not in existing_categories)]
        # 问答补查若没有找到新引文，仍把上一轮的引文交给界面。
        elif not claims:
            claims = old_claims
        notice = notice or old_result.get("notice")
    
    return {**data, 
            "reading": {"claims": claims, "notice": notice},
            "reading_sources": {study.corpus().paper_id: item
                                for study, item in zip(studies, state["attachments"])}}


def review_documents(state: dict) -> dict:
    """判断是否需要补充证据。
    """
    if state["document_plan"]["operation"] == "multi_analysis":
        missing = any(not claims for row in state["evidence"] for claims in row["claims"].values())
    else:
        claims = state["reading"]["claims"]
        missing = (set(ANALYSIS_FIELDS) - {claim["category"] for claim in claims}
                   if state["action"] == "analyze" else not claims)
    return {"document_needs_evidence": bool(missing)}
