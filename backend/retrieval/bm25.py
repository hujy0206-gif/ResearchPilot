"""面向单篇论文的 BM25 检索，保留片段原始顺序以稳定处理并列结果。
将问题和证据分词，以 BM25 分数返回相关片段。
"""

from collections import Counter
import math
import re
import unicodedata

from backend.core import constants
from backend.ingestion.chunker import PaperChunk

_CONCEPTS = {
    "研究问题": "research objective aim problem hypothesis",
    "方法": "method model approach architecture algorithm",
    "数据集": "dataset data cohort benchmark",
    "实验": "experiment evaluation baseline",
    "指标": "metric accuracy score performance",
    "结果": "result findings performance",
    "结论": "conclusion findings",
    "局限": "limitation limitations",
}
"""中文概念-->英文检索词映射"""
_STOP = set("a an the of on in to and is are was were what how which this paper study".split())
"""停用词集合，避免这些高频词进入bm25打分"""

def _tokens(text):
    """归一化英文词形的常见复数，并用二元组索引连续中文。逐个产出规整后的检索词项
    参数：text：待分词的查询或语料文本。

    """
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?|[\u3400-\u9fff]+",
                       unicodedata.normalize("NFKC", text).casefold())
    for word in words:
        if word in _STOP:
            continue
        if "\u3400" <= word[0] <= "\u9fff":
            yield from (word[i:i + 2] for i in range(max(1, len(word) - 1)))
        else:
            yield word[:-1] if len(word) > 4 and word.endswith("s") else word



def retrieve(chunks: tuple[PaperChunk, ...], query: str, limit: int = constants.BM25_TOP_K) -> list[PaperChunk]:
    """返回按bm25排序的、有词项命中的非参考文献候选。
    参数
        chunks：仅供本次检索的候选原文。
        query：用户问题或关键词。
        limit：最多返回的命中数。
    """
    words = set(_tokens(query))
    # 中文问题提到“方法”等研究概念时，也检索英文论文里对应的词。
    for concept, synonyms in _CONCEPTS.items():
        if concept in query:
            words.update(_tokens(synonyms))
    if not words:
        return []
    corpus = [(chunk, Counter(_tokens(chunk.section + " " + chunk.content)))
              for chunk in chunks if chunk.kind != "references"]
    if not corpus:
        return []
    average = sum(sum(tokens.values()) for _, tokens in corpus) / len(corpus) or 1
    # 每个片段对同一词项只计一次。命中的片段越少，该词区分候选的权重越高。
    frequencies = Counter(term for _, tokens in corpus for term in words.intersection(tokens))
    ranked = []
    smoothing = constants.BM25_IDF_SMOOTHING
    for chunk, tokens in corpus:
        weighted_length = constants.BM25_B * sum(tokens.values()) / average
        norm = constants.BM25_K1 * (1 - constants.BM25_B + weighted_length)
        score = sum(
            math.log1p((len(corpus) - frequencies[term] + smoothing) / (frequencies[term] + smoothing))
            * tokens[term] * (constants.BM25_K1 + 1) / (tokens[term] + norm)
            for term in words.intersection(tokens)
        )
        if score > 0:
            ranked.append((score, chunk))
    # 只返回有正分的片段。分数相同则沿用原文顺序，没有命中时返回空列表。
    return [chunk for _, chunk in sorted(ranked, key=lambda hit: -hit[0])[:limit]]
