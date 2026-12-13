"""LangGraph 条件路由与有界补检索策略。

使用用户批准后的计划选择下一节点。
需要补搜时，根据覆盖缺口和历史查询生成候选词。
本模块只返回节点名称或查询列表，图负责登记轮数、分发查询和执行检索。

模块职责
    从批准计划和搜索覆盖选择后续图节点，并构造有界的补检索任务。
"""

import re

from backend.core import constants

def route_approved_plan(state: dict) -> str:
    """取消任务时结束。计划获批后，纯检索进入搜索；精读或对照在附件足够时进入论文审批。
    根据当前状态state，读批准后的计划、附件和取消状态。
    返回下一阶段节点名称(结束、审批论文或搜索)。
    """
    if state.get("cancelled"): # 用户取消直接结束
        return "finish"
    mode = state["plan"]["mode"]  # 取计划中的任务模式
    count = len(state.get("attachments", [])) # 已上传附件数量
    sufficient = count >= (constants.COMPARISON_MIN_PAPERS if mode == "compare" else 1)
    # 精读至少需要一个附件，对照需要达到最少论文数；纯检索不使用此条件跳过搜索。
    return "approve_papers" if mode != "search" and sufficient else "dispatch_search"


def _unused_queries(state: dict) -> list[str]:
    """用未覆盖主题和较短查询补充检索，避免重复发出已执行的查询。
    返回受最大查询数约束的、过滤了已查询词的补检索词。
    """
    plan = state["plan"]
    seen = {query.casefold() for query in state.get("searched_queries", [])}
    candidates = []
    # 优先尝试缺口对应的查询，再尝试计划内的子主题和检索词。超过两个词时也尝试去掉末词以放宽检索。
    for query in [*state.get("missing_queries", []), *plan.get("subtopics", []), *plan["queries"]]:
        words = re.findall(r"[\w.-]+", query) # 原始查询按词拆分
        #候选：原始查询，或者去掉最后一个词的子查询（词数大于2）
        candidates.extend([query, " ".join(words[:-1]) if len(words) > 2 else ""])
    for query in plan["queries"]:
        candidates.extend([f"{query} methods", f"{query} benchmark"])
        # 这些扩展排在缺口、子主题和原查询的候选之后。
    # casefold 键用于排除历史查询及本轮重复项，字典值保留首次入选时的大小写和顺序。
    pending = {}
    for value in candidates:
        query = value.strip()[:constants.SEARCH_QUERY_MAX_CHARS]  #截断到查询长度上限
        if query and query.casefold() not in seen:
            pending.setdefault(query.casefold(), query)#去重
    return list(pending.values())[:constants.SEARCH_MAX_QUERIES]#截断


def supplemental_queries(state: dict) -> list[str]:
    """在补搜轮数预算内生成下一批查询词。首轮搜索不占用补搜轮数。
    达到上限或没有新查询时返回空列表，调用方据此退出补搜分支。
    返回可执行的补充检索词。达到轮数上限时为空列表。
    """
    if state.get("round", 0) >= constants.WORKFLOW_MAX_SUPPLEMENTAL_ROUNDS:
        return []
    return _unused_queries(state)
