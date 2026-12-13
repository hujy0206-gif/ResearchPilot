"""semantic_scholar 论文检索接口适配。

模块职责
    提交 Academic Graph 查询并将返回的元数据转成标准论文。
"""

import os


import httpx

from backend.core import constants
from backend.agent.search_plan import SearchPlan
from backend.database.paper import Paper
from backend.tools.paper_details import http_url, normalize_doi


def request_page(client: httpx.Client, query: str, plan: SearchPlan) -> httpx.Response:
    """构造 Semantic Scholar relevance search 请求，年份范围含首尾。

    参数
        client：复用的 HTTP 客户端。
        query：图谱 API 的检索词。
        plan：可选年份及其他搜索约束。

    返回
        Semantic Scholar 请求的 HTTP 响应。
    """
    # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
    # params = {"query": query, "limit": 15, "fields": (
    params = {"query": query, "limit": constants.SEARCH_RESULTS_PER_SOURCE_QUERY, "fields": (
        "paperId,title,abstract,authors,year,externalIds,venue,citationCount,"
        "url,isOpenAccess,openAccessPdf"
    )}
    if plan.start_year or plan.end_year:
        params["year"] = f"{plan.start_year or ''}-{plan.end_year or ''}"
    key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    headers = {"x-api-key": key} if key else {}
    return client.get("https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers)


def semantic_paper(row: dict) -> Paper:
    """把 Semantic Scholar Graph API 记录转换为统一模型。

    参数
        row：Graph API 原始论文记录。

    返回
        提取 DOI、作者、开放链接后的 Paper。
    """
    ids = row.get("externalIds") or {}
    return Paper(
        paper_id=f"s2:{row['paperId']}", title=row["title"], abstract=row.get("abstract"),
        authors=[a["name"] for a in row.get("authors") or [] if a.get("name")],
        year=row.get("year"), doi=normalize_doi(ids.get("DOI")), arxiv_id=ids.get("ArXiv"),
        pmid=ids.get("PubMed"), venue=row.get("venue") or None,
        citation_count=row.get("citationCount"), sources=["Semantic Scholar"],
        paper_url=http_url(row.get("url")), pdf_url=http_url((row.get("openAccessPdf") or {}).get("url")),
        is_open_access=row.get("isOpenAccess"),
    )
