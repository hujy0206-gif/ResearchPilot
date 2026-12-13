"""按论文标识去指定数据源查询论文，返回查询结果，并对查询结果实现排名计分。
并处理限流、分页上限和记录校验。没有实现翻页
"""

import time

import httpx

from backend.core import constants
from backend.agent.search_plan import SearchPlan
from backend.data_sources import arxiv, openalex, semantic_scholar
from backend.database.paper import Paper


def fetch_source(name: str, plan: SearchPlan) -> tuple[list[tuple[Paper, float]], list[str], int]:
    """依次查询一个数据源。保留已成功的结果，限流时停止对该来源发起请求。

    参数
        name：受支持的数据源展示名。
        plan：本轮查询词和年份范围。

    返回
        带分数命中、用户可见问题与成功查询数的三元组。
    """
    # 返回三元组 (hits, issues, succeeded)：
    # hits 是 [(Paper, 分数), ...]；
    # issues 是人类可读的问题描述列表；
    # succeeded 是成功完成的查询数量。
    hits, issues, succeeded = [], [], 0
    semantic = name == "Semantic Scholar"
    adapter, mapper, result_key = {
        "Semantic Scholar": (semantic_scholar, semantic_scholar.semantic_paper, "data"),
        "OpenAlex": (openalex, openalex.openalex_paper, "results"),
        "arXiv": (arxiv, arxiv.arxiv_paper, None),
    }[name]
    # 复用 HTTP 连接并统一应用超时。
    with httpx.Client(timeout=constants.SEARCH_TIMEOUT_SECONDS) as client:
        for index, query in enumerate(plan.queries):
            if index and semantic:
                time.sleep(constants.SEMANTIC_SCHOLAR_REQUEST_INTERVAL_SECONDS)
                 # 等待 1.1 秒。Semantic Scholar 的公开 API 有严格速率限制（约 1 请求/秒），
            try:
                response = adapter.request_page(client, query, plan)
                # 提前拦截非成功的 HTTP 状态，避免误把错误正文视为记录。
                response.raise_for_status()
                if result_key is None:
                    rows = arxiv.entries(response.content)
                else:
                    data = response.json()
                    rows = data.get(result_key) if isinstance(data, dict) else None
                if not isinstance(rows, list):
                    raise ValueError("数据源响应结构异常")
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                issues.append(f"{name} 第 {index + 1} 个查询返回 HTTP {status}。")
                if status in {401, 403, 429}:
                # 401 未授权、403 禁止、429 限流：继续请求大概率仍失败。
                    break
                continue
            except (httpx.RequestError, ValueError) as exc:
                issues.append(f"{name} 第 {index + 1} 个查询失败（{type(exc).__name__}）。")
                continue
            succeeded += 1
            skipped = 0
            for rank, row in enumerate(rows, start=1):
                try:
                    paper = mapper(row)
                    if not paper.title.strip():
                        raise ValueError("缺少标题")
                except (KeyError, TypeError, AttributeError, ValueError):
                    skipped += 1
                    continue
                if plan.start_year and (paper.year is None or paper.year < plan.start_year):
                    continue
                if plan.end_year and (paper.year is None or paper.year > plan.end_year):
                    continue
                hits.append((paper, 1 / (constants.RRF_RANK_CONSTANT + rank)))
            if skipped:
                issues.append(f"{name} 第 {index + 1} 个查询跳过 {skipped} 条格式不完整的记录。")
    return hits, issues, succeeded


