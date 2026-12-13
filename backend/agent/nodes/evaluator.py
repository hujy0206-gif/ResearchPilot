"""评价检索覆盖、引用来源和全文缺口，给工作流提供补检索信号。

模块职责
    从查询记录、候选论文和证据结果计算覆盖缺口，供图决定是否补检索。
"""

import re
from backend.core import constants

def uncovered_subtopics(subtopics: list[str], candidates: list[dict]) -> list[str]:
    """用候选论文的标题和摘要估算子主题覆盖情况。返回未被候选覆盖的子主题。

    参数
        subtopics：计划中的子主题。
        candidates：含标题与摘要的论文候选。
    """
    # 每篇候选各用一份标题和摘要参与匹配。缺少摘要时只用标题。
    documents = [
        (paper["title"] + " " + (paper.get("abstract") or "")).casefold()
        for candidate in candidates for paper in [candidate["paper"]]
    ]
    missing = []
    for topic in subtopics:
        terms = set(re.findall(r"[\w]+", topic.casefold()))
        # 只要有一篇候选达到词项命中比例，就算覆盖该子主题。没有可匹配词项的主题会跳过。
        if terms and not any(
            sum(term in document for term in terms) / len(terms) >= constants.WORKFLOW_TOPIC_COVERAGE_MIN_RATIO
            for document in documents
        ):
            missing.append(topic)
    return missing


def search_gaps(state: dict, candidates: list[dict]) -> list[str]:
    """检查候选数量、零命中查询和子主题覆盖情况，供 review_search 判断是否补搜。

    参数
        state：LangGraph 传给 review_search 的研究状态。这里读取已批准的计划和历次查询记录。
        candidates：review_search 刚合并的候选论文，用于检查数量和主题覆盖。

    返回
        每项缺口对应一条提示；三项检查都通过时返回空列表。
    """
    mode = state["plan"]["mode"]

    # 最少目标论文数
    target = constants.WORKFLOW_TARGET_CANDIDATES if mode == "search" else (
        constants.COMPARISON_MIN_PAPERS if mode == "compare" else 1
    )
    notes = []
    if len(candidates) < target:
        notes.append(f"候选论文 {len(candidates)} 篇，当前目标至少 {target} 篇。")
   
    # 记录至少有一次零命中的查询，按首次零命中的顺序去重。没有检索记录或每次都有论文时，empty 为 []。
    empty = list(dict.fromkeys(row["query"] for row in state.get("query_results", []) if not row["papers"]))
    if empty:
        notes.append("未有论文命中的查询：" + "、".join(empty))
    uncovered = uncovered_subtopics(state["plan"]["subtopics"], candidates)
    if uncovered:
        notes.append("候选摘要未覆盖的子主题：" + "、".join(uncovered))
    return notes


def evidence_gaps(rows: list[dict]) -> list[str]:
    """显式记录未覆盖的维度、摘要级证据和缺少来源的论文。

    参数
        rows：每篇论文的分析字段、证据范围和来源。

    返回
        缺少字段、全文或可定位来源的提示列表。
    """
    notes = []
    for row in rows:
        paper = row["paper"]
        # 一个维度可以有多条引文。这里统计完全没有引文的维度。
        missing = [key for key, claims in row["claims"].items() if not claims]
        if missing:
            notes.append(f"《{paper['title']}》缺少 {len(missing)} 项维度的可定位证据。")
        if row["scope"] == "摘要":
            notes.append(f"《{paper['title']}》仅有摘要证据。")
        # DOI、论文链接、本地 PDF 任有一种就可以追溯来源。
        if not (paper.get("doi") or paper.get("paper_url") or row.get("pdf_key")):
            notes.append(f"《{paper['title']}》缺少 DOI、论文链接或本地 PDF。")
    return notes
