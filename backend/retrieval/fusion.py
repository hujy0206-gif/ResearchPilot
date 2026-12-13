"""跨数据源论文去重与排名融合。

模块职责
    根据强标识和版本约束合并多源论文，按跨列表得分排序。
"""

import unicodedata
# Unicode 规范化（NFKC），处理全角/半角、兼容字符等差异。
from backend.core import constants
from backend.data_sources.arxiv import normalize_arxiv_id
from backend.database.paper import Paper


def normalized(value: str) -> str:
    """标题规范化，折叠标题及作者姓名中的大小写、宽度和标点差异。
    """
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())
    # NFKC：Unicode 兼容分解+组合，把全角字符、兼容字符等折叠为规范形式（如全角 "Ａ" → "A"）。
    # casefold()：比 lower() 更彻底的大小写折叠，适合跨语言比较。
    # c.isalnum()：只保留字母和数字，丢弃空格、标点、连字符等。
    # 最终把字符逐个拼接成无分隔的比较键，例如 "Multimodal Models!" → "multimodalmodels"。

def same_paper(left: Paper, right: Paper) -> bool:
    """通过标识符判断两篇论文是否是同一版本，优先匹配稳定标识符。已知标识符冲突时保留独立出版版本。
        两者可以归为同一版本时为 True。
    """
    if left.paper_id == right.paper_id:
        return True
    pairs = (
        (left.doi, right.doi),
        (normalize_arxiv_id(left.arxiv_id), normalize_arxiv_id(right.arxiv_id)),
        (left.pmid, right.pmid),
    )
    if any(a and b and a.casefold() != b.casefold() for a, b in pairs):
        return False
    if any(a and b for a, b in pairs):
        return True
    if any(p.arxiv_id or (p.doi or "").startswith("10.48550/arxiv.") for p in (left, right)):
        return False
    # 如果任一方是 arXiv 版本而另一方没有可对齐的标识符，则不按标题模糊合并，避免把预印本和正式版误合并。
    return bool(
        left.year and left.year == right.year and normalized(left.title) == normalized(right.title)
        and left.authors and right.authors and normalized(left.authors[0]) == normalized(right.authors[0])
    )


def fuse(hits: list[tuple[Paper, float]]) -> list[Paper]:
    """输入 (Paper, 分数) 命中列表，输出去重并融合后的 Paper 列表。
    累加倒数排名并补全缺失元数据，再以引用量和标题处理同分项。
    参数
        hits：论文及其各次检索得分的列表。
    返回
        去重、补全来源与重新排序后的 Paper 列表。
    """
    groups: list[tuple[Paper, float, set[str]]] = []
    # groups 保存去重后的分组，每个元素是 (代表 Paper, 累计分数, 已见 paper_id 集合)。
    # aliases 用于记录该组已经吸收过的所有 paper_id，避免同一 paper_id 重复合并。
    for paper, score in hits:
        for index, (current, total, aliases) in enumerate(groups):
            if paper.paper_id not in aliases and not same_paper(current, paper):
                continue
            fields = current.model_dump()
            # 找到可合并的组后，把组代表 current 转成 dict，便于逐字段处理。
            for name, value in paper.model_dump().items():
                if fields[name] in (None, "", []):
                    fields[name] = value
            fields["sources"] = list(dict.fromkeys(current.sources + paper.sources))
            fields["citation_count"] = max(
                (c for c in (current.citation_count, paper.citation_count) if c is not None),
                default=None,
            )
            if paper.is_open_access:
                fields["is_open_access"] = True
            groups[index] = (Paper.model_validate(fields), total + score, aliases | {paper.paper_id})
            break
        else:
            groups.append((paper, score, {paper.paper_id}))
    ranked = sorted(
        groups, key=lambda item: (-item[1], -(item[0].citation_count or 0), item[0].title.casefold())
    )
    # 排名与元数据合并完成后再截断，避免重复命中提前占据名额。
    return [paper for paper, _, _ in ranked[:constants.SEARCH_MAX_MERGED_PAPERS]]
