"""并行的论文检索，汇总检索结果，也提供离线演示。

模块职责
    输入 SearchPlan 并调用各来源，返回去重排序结果及部分失败信息。
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from backend.core import constants
from backend.agent.search_plan import SearchPlan
from backend.database.paper import Paper
from backend.retrieval.fusion import fuse
from backend.tools.academic_search import fetch_source
from backend.core.config import MAX_WORKER

class SearchResult(BaseModel):
    """三源检索的合并结果，包含paper元数据列表，警告issue列表和本次检索结果succeed。

    构造参数与字段
        papers 是去重论文，issues 是各源提示，succeeded 是成功的来源查询次数。

    构造结果
        SearchResult 类型的实例。
    """

    papers: list[Paper]
    issues: list[str]
    succeeded: int
 


def search_papers(
    plan: SearchPlan, fetch: Callable = fetch_source,
) -> SearchResult:
    """并行检索已配置的学术来源，返回检索到的论文和相关警告信息,固定来源顺序保证平分时可重现。

    参数
        plan：接收检索计划 plan,查询词和起止年份。
        fetch：可注入检索函数。

    返回
        合并且排序的 SearchResult，保留各源错误及成功次数。
    """
    with ThreadPoolExecutor(max_workers=MAX_WORKER) as pool:
        # 按配置的来源顺序收集结果，让并发请求的完成先后不影响平分时的论文顺序。
        results = list(pool.map(lambda source: fetch(source, plan), constants.ACADEMIC_SOURCES))
    #pool.map:对每个source并行执行lambda返回结果迭代器

    return SearchResult(
        papers=fuse([hit for hits, _, _ in results for hit in hits]),
        issues=[issue for _, issues, _ in results for issue in issues],
        succeeded=sum(count for _, _, count in results),
    )


def demo_search(plan: SearchPlan) -> SearchResult:
    """用明确标注的虚构论文演示合并、筛选和收藏。作为离线测试

    参数
        plan：演示使用的查询窗口，年份仍用于筛选。

    返回
        固定合成数据产生的 SearchResult，适合离线验证。
    """
    rows = [
        Paper(paper_id="demo:1", title="Multimodal Models for Scientific Documents", year=2025,
              authors=["Demo Author"], venue="演示刊物", abstract="演示摘要：比较图文融合策略。",
              sources=["演示 / Semantic Scholar"], doi="10.0000/demo.1"),
        Paper(paper_id="demo:2", title="Multimodal Models for Scientific Documents", year=2025,
              authors=["Demo Author"], sources=["演示 / OpenAlex"], doi="10.0000/demo.1"),
        Paper(paper_id="demo:3", title="Vision-Language Retrieval for Research Papers", year=2024,
              authors=["Demo Researcher"], sources=["演示 / OpenAlex"]),
    ]
    start_year = plan.start_year or constants.SEARCH_MIN_YEAR
    end_year = plan.end_year or constants.SEARCH_MAX_YEAR
    hits = [
        (paper, 1 / (constants.RRF_RANK_CONSTANT + rank))
        for rank, paper in enumerate(rows, start=1)
        if start_year <= paper.year <= end_year
    ]
    return SearchResult(papers=fuse(hits), issues=[], succeeded=2)
