"""单篇论文证据检索入口。在批准的一篇论文中。对query进行召回与补充取证。
"""

from backend.core import constants
from backend.ingestion.chunker import PaperChunk
from backend.ingestion.pdf_parser import ParsedPaper
from backend.retrieval.bm25 import retrieve


def retrieve_paper(paper: ParsedPaper, question: str, limit: int = constants.BM25_TOP_K) -> list[PaperChunk]:
    """当前已解析论文的正文与表格中找候选证据。返回相关正文和表格片段。
    参数
        paper：本次已解析的论文。
        question：检索用的原始问题。
        limit：最大命中数。
    """
    return retrieve(paper.chunks, question, limit=limit)


def supplemental_hits(paper: ParsedPaper, query: str) -> list[PaperChunk]:
    """补证先尝试首轮之外的相关片段，再回落至原排序。返回优先排入首轮范围外候选的相关证据。
    参数
        paper：已审批的本篇论文。
        query：需要补证的维度或问题。
    返回
        
    """
    expanded = retrieve_paper(paper, query, limit=constants.DOCUMENT_SUPPLEMENT_TOP_K)
    # 补证时优先尝试首轮名额之外的命中，再接回首轮片段。
    return [*expanded[constants.BM25_TOP_K:], *expanded[:constants.BM25_TOP_K]]
