"""openalex 论文检索接口适配。
构造 OpenAlex Works 请求
恢复 OpenAlex 倒排摘要并映射作者、标识符和开放获取信息。

模块职责
    提交 Works 查询并恢复倒排索引格式的摘要，返回统一论文记录。
"""

import os
import re

import httpx

from backend.core import constants
from backend.agent.search_plan import SearchPlan
from backend.database.paper import Paper
from backend.tools.paper_details import http_url, normalize_doi


def request_page(client: httpx.Client, query: str, plan: SearchPlan) -> httpx.Response:
    """构造 OpenAlex Works 请求，包括日期边界和可选 API Key。

    参数
        client：复用的 HTTP 客户端。
        query：要提交的检索词。
        plan：包含可选年份范围的检索约束。

    返回
        尚未标准化记录的 Works API HTTP 响应。
    """
    # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
    # params = {"search": query, "per_page": 15}
    params = {"search": query, "per_page": constants.SEARCH_RESULTS_PER_SOURCE_QUERY}
    filters = []
    if plan.start_year:
        filters.append(f"from_publication_date:{plan.start_year}-01-01")
    if plan.end_year:
        filters.append(f"to_publication_date:{plan.end_year}-12-31")
    if filters:
        params["filter"] = ",".join(filters)
    key = os.getenv("OPENALEX_API_KEY")
    if key:
        params["api_key"] = key
    return client.get("https://api.openalex.org/works", params=params)
    # 使用传入的 httpx.Client 向 OpenAlex Works 端点发送 GET 请求，并携带上述 params，返回响应对象。

def openalex_paper(row: dict) -> Paper:
    """恢复 OpenAlex 倒排摘要并映射作者、标识符和开放获取信息。

    参数
        row：OpenAlex Works 返回的一条原始记录。

    返回
        恢复摘要并统一元数据后的 Paper。
    """
    primary = row.get("primary_location") or {}#主要出版位置
    best_oa = row.get("best_oa_location") or {}#最佳开放获取位置
    ids = row.get("ids") or {}#ids 字段（包含 pmid、pmcid 等外部标识符）
    words = [(index, word) for word, positions in (row.get("abstract_inverted_index") or {}).items()
             for index in positions]
    locations = [best_oa, primary, *(row.get("locations") or [])]
    arxiv_id = None
    for location in locations:
        url = location.get("landing_page_url") or ""
        match = re.match(r"https?://(?:www\.)?arxiv\.org/abs/([^?#]+)", url, re.I)
        if match:
            arxiv_id = match[1]
            break
    return Paper(
        paper_id=f"openalex:{row['id'].rsplit('/', 1)[-1]}", title=row["title"],
        abstract=" ".join(word for _, word in sorted(words)) or None,
        authors=[a["author"]["display_name"] for a in row.get("authorships") or []
                 if (a.get("author") or {}).get("display_name")],
        year=row.get("publication_year"), doi=normalize_doi(row.get("doi")), arxiv_id=arxiv_id,
        pmid=ids["pmid"].rsplit("/", 1)[-1] if ids.get("pmid") else None,
        venue=(primary.get("source") or {}).get("display_name"),
        citation_count=row.get("cited_by_count"), sources=["OpenAlex"],
        paper_url=http_url(primary.get("landing_page_url")) or http_url(row["id"]),
        pdf_url=http_url(best_oa.get("pdf_url")),
        is_open_access=(row.get("open_access") or {}).get("is_oa"),
    )
