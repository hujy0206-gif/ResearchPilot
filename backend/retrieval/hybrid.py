"""以 BM25、稠密召回和 RRF 为多论文问题组织证据。

模块职责
    融合 BM25 和语义候选，再按 BGE 评分重排高位候选。
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from backend.core import constants
from backend.ingestion.chunker import PaperChunk
from backend.retrieval.bm25 import retrieve
from backend.retrieval.reranker import rerank_bge
from backend.retrieval.vector_store import dense_retrieve


@dataclass(frozen=True)
class HybridResult:
    """混合检索输出。
    构造参数与字段
        chunks 是最终排序的证据片段，notices 是召回或重排的降级提示。
    """
    chunks: tuple[PaperChunk, ...]
    notices: tuple[str, ...]


def hybrid_retrieve(
    corpus: tuple[PaperChunk, ...], question: str, path: Path,
    dense: Callable = dense_retrieve, rerank: Callable = rerank_bge,
) -> HybridResult:
    """融合两个召回榜单，保留全部候选给上层按论文分配证据预算。

    参数
        corpus：允许检索的片段语料。
        question：用户问题。
        path：本地 Chroma 目录。
        dense：可替换的稠密召回函数。
        rerank：可替换的重排函数。

    返回
        HybridResult，含融合排序片段与可选降级提示。
    """
    corpus = tuple(c for c in corpus if c.kind != "references")
    if not corpus:
        return HybridResult((), ())
    notices, scores, chunks = [], {}, {}
    lexical = retrieve(corpus, question) #用bm25找词匹配字段
    try:
        semantic = dense(corpus, question, path, constants.HYBRID_DENSE_TOP_K)
        #BGE-M3和Chroma按语义查找字段
    except Exception:
        semantic = []
        notices.append("BGE-M3 或 Chroma 不可用，本次使用 BM25 召回。")
    # 按名次累加，两路都召回同一片段时，两份分数计入同一个 chunk_id。
    for ranking in (lexical, semantic):
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (constants.RRF_RANK_CONSTANT + rank)
            chunks[chunk.chunk_id] = chunk
    ranked = [chunks[key] for key in sorted(scores, key=scores.__getitem__, reverse=True)]
    if ranked:
        # 只重排融合榜单的前段，后面的候选保持原顺序，供上层按论文分配证据。
        head = ranked[:constants.HYBRID_RERANK_TOP_K]
        try:
            ranked = [*rerank(question, head), *ranked[len(head):]]
        except Exception:
            notices.append("BGE 重排不可用，保留召回融合顺序。") 
    return HybridResult(tuple(ranked), tuple(notices))
