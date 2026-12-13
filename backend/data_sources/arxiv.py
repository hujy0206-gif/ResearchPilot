"""通过 arXiv 官方 Atom API 获取论文记录及稳定的预印本标识。
返回

模块职责
    提交限频的 Atom 请求并标准化预印本 ID、版本和开放获取 PDF 链接。
"""

from datetime import date
import re
from threading import Lock
from time import monotonic, sleep
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
import httpx

from backend.agent.search_plan import SearchPlan
from backend.core import constants
from backend.database.paper import Paper

_NS = {"a": "http://www.w3.org/2005/Atom"}
_IDENTIFIER = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][a-z0-9.-]*/\d{7})(?:v\d+)?", re.I)
_QUERY = "https://export.arxiv.org/api/query"
_LOCK = Lock()
_last_request: float | None = None


def normalize_arxiv_id(value: str | None) -> str | None:
    """提取有效 ID 并去掉版本后缀，兼容新版与带学科路径的旧 ID。
    参数
        value：可能带版本后缀的 arXiv 标识。
    返回
        规范化的无版本 ID，非法或缺值时为 None。
    """
    if not value:
        return None
    identifier = re.sub(r"v\d+$", "", value.strip(), flags=re.I)
    return identifier.casefold() if _IDENTIFIER.fullmatch(identifier) else None


def request_page(client: httpx.Client, query: str, plan: SearchPlan) -> httpx.Response:
    """串行发出 Atom 查询，按全进程限频并限制响应正文大小。

    参数
        client：复用的 HTTP 客户端。
        query：本轮检索短语。
        plan：年份与查询约束。

    返回
        已缓存正文的 Atom HTTP 响应。限频、超限及请求异常按数据源策略处理。
    """
    phrase = " ".join(query.replace('"', " ").replace("\\", " ").split())
    expression = f'all:"{phrase}"'
    if plan.start_year or plan.end_year:
        start = plan.start_year or constants.SEARCH_MIN_YEAR
        end = plan.end_year or constants.SEARCH_MAX_YEAR
        expression += f" AND submittedDate:[{start}01010000 TO {end}12312359]"
    params = {"search_query": expression, "max_results": constants.SEARCH_RESULTS_PER_SOURCE_QUERY}
    global _last_request
    # 所有并发查询共用上次请求的时间，持锁等待能保证相邻请求之间留出间隔。
    with _LOCK:
        if _last_request is not None:
            # 按来源约定的间隔等待下一次请求。
            sleep(max(0, constants.ARXIV_REQUEST_INTERVAL_SECONDS - (monotonic() - _last_request)))
        _last_request = monotonic()
        with client.stream("GET", _QUERY, params=params, headers={"User-Agent": "ResearchPilot/1.0"}) as response:
            # 提前拦截非成功的 HTTP 状态，避免误把错误正文视为记录。
            response.raise_for_status()
            content = bytearray()
            for block in response.iter_bytes():
                content.extend(block)
                if len(content) > constants.ARXIV_FEED_MAX_BYTES:
                    raise ValueError("arXiv Atom 响应超出上限")
    return httpx.Response(response.status_code, request=response.request, content=bytes(content))


def entries(data: bytes) -> list:
    """解码 Atom 结果，拒绝 XML 实体扩展和错误条目。

    参数
        data：arXiv Atom 响应的原始字节。

    返回
        论文条目的 XML 元素列表；无效格式、受禁止的 XML 或查询错误时抛出 ValueError。
    """
    try:
        root = ElementTree.fromstring(data)
    except (ParseError, DefusedXmlException) as exc:
        raise ValueError("无效的 arXiv Atom feed") from exc
    if root.tag != f"{{{_NS['a']}}}feed":
        raise ValueError("无效的 arXiv Atom feed")
    result = root.findall("a:entry", _NS)
    if any("/api/errors" in entry.findtext("a:id", "", _NS) for entry in result):
        raise ValueError("arXiv 拒绝查询")
    return result


def arxiv_paper(entry) -> Paper:
    """保留版本链接，并用 arXiv DOI 标识预印本，避免覆盖正式版 DOI。

    参数
        entry：Atom feed 内单条记录。

    返回
        含规范 ID 和具体版本链接的 Paper。
    """
    url = entry.findtext("a:id", "", _NS)
    path = urlsplit(url).path
    # 保留版本号来生成可打开的页面和 PDF 链接，跨来源去重使用去掉版本号的 ID。
    version = path.removeprefix("/abs/")
    identifier = normalize_arxiv_id(version)
    if not path.startswith("/abs/") or not identifier:
        raise ValueError("缺少有效 arXiv ID")
    title = " ".join(entry.findtext("a:title", "", _NS).split())
    abstract = " ".join(entry.findtext("a:summary", "", _NS).split())
    published = entry.findtext("a:published", "", _NS)
    return Paper(
        paper_id=f"arxiv:{identifier}", title=title, abstract=abstract or None,
        authors=[name.text.strip() for name in entry.findall("a:author/a:name", _NS) if name.text],
        year=date.fromisoformat(published.partition("T")[0]).year if published else None,
        doi=f"10.48550/arxiv.{identifier}", arxiv_id=identifier, venue="arXiv",
        sources=["arXiv"], paper_url=f"https://arxiv.org/abs/{version}",
        pdf_url=f"https://arxiv.org/pdf/{version}", is_open_access=True,
    )
