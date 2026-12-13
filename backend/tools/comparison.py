"""F03 多论文对照与跨论文问答，引用保留每篇论文的证据边界。
模块职责
    分析多篇论文的可比较字段，返回带论文、章节及页码的证据。
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re  

from backend.core import constants
from backend.database.paper import Paper
from backend.ingestion.chunker import PaperChunk, split_paragraph
from backend.ingestion.pdf_parser import ParsedPaper
from backend.retrieval.hybrid import hybrid_retrieve
from backend.tools.pdf_tools import EvidenceClaim, ReadingResult, _claim_from_excerpt, _read
from backend.tools.retrieval_tools import retrieve_paper, supplemental_hits

DIMENSIONS = {
    "problem": ("研究问题", "research problem objective aim hypothesis", ("abstract", "introduction")),
    "architecture": ("模型架构与方法", "architecture model method algorithm network framework 方法 架构",
                     ("methods",)),
    "innovation": ("创新点", "novel novelty contribution 新颖 创新 贡献", ("introduction", "methods")),
    "dataset": ("数据集", "dataset benchmark cohort participants 数据集 队列 样本", ("experiments", "methods")),
    "metric": ("实验指标与结果", "accuracy precision recall f1 auroc rmse metric performance 指标 结果 准确率",
               ("experiments",)),
    "strengths": ("优点", "advantage strength outperform improvement 优点 优势 提升",
                  ("experiments", "discussion", "conclusion")),
    "limitations": ("局限", "limitation limitations drawback restrict weakness 局限 缺点",
                    ("limitations", "discussion", "conclusion")),
}
"""    多论文对照的七个维度"""

@dataclass(frozen=True)
class Study: # 一篇论文的运行时对象
    """论文分析使用的运行时输入。
    构造参数与字段
        paper 是论文的元数据，parsed 是可选的解析后全文，pdf_key 定位附件，notice 提示来源缺口。
    """

    paper: Paper     # 数据库中论文元数据
    parsed: ParsedPaper | None = None   # 解析后的论文（可选）
    pdf_key: str | None = None  # 论文哈希键（可选）
    notice: str | None = None   # 可选的提示

    def corpus(self) -> ParsedPaper:
        """返回本实例的全文解析后的论文；仅有摘要时使用无页码的来源片段。
        """
        
        #有解析后的全文   且含非参考文献片段，直接返回
        if self.parsed and any(chunk.kind != "references" for chunk in self.parsed.chunks):
            return self.parsed
        
        key = f"abstract:{self.paper.paper_id}" 

        #优先paper字段，其次解析后的全文 取摘要
        abstract = self.paper.abstract or (self.parsed.abstract if self.parsed else "")
        
        parts = split_paragraph(abstract)# 切分摘要

        chunks = tuple(PaperChunk(key, f"{key}:{index}", "摘要", "abstract", 0, 0, "text", part, "abstract")
                       for index, part in enumerate(parts, start=1))
        return ParsedPaper(key, self.paper.title, abstract, 0, chunks, (), ())


def _explicit_match(chunk: PaperChunk, words: str) -> bool:
    """检查结论类字段是否含有明确词项。片段中至少有一个明确词项匹配时为 True。
    """
    return any(token in chunk.content if not token.isascii()
               else re.search(rf"\b{re.escape(token)}\w*", chunk.content, re.I)
               for token in words.split())



def analyze_study(study: Study, generate=None, *, supplement: bool = False) -> ReadingResult:
    """
    从单篇论文中按七个预设维度提取证据，用于多论文对照。
    每个维度用预设检索词进行 BM25 召回，优先保留片段内容明确命中检索词的候选，
    再用该维度的优先章节补充。合并各维度的证据后，调用生成器提取结构化结论并校验引文。
    生成器不可用或调用失败时，返回可用的原文摘录。
    参数
        study：论文及其全文或摘要。
        generate：可替换的结构化生成器。
        supplement：是否优先尝试首轮以外的候选。
    """

    # 整次分析只读取这篇论文。没有可用全文时，corpus() 会提供不带页码的摘要片段。
    paper = study.corpus()

    # evidence 按片段 ID 保存模型候选，fallback 保存模型不可用时可展示的原文摘录。
    evidence, fallback = {}, []

    # 每个维度分别定义检索词和优先章节，展示名称留在后面构造提示词时使用。
    for key, (_, query, kinds) in DIMENSIONS.items():
        
        # 先用维度的检索词做 BM25 召回
        ranked = supplemental_hits(paper, query) if supplement else retrieve_paper(paper, query)
        
        preferred = [c for c in paper.chunks if c.kind in kinds]
        # 明确命中正文词项的片段排在前面。按首次出现顺序去重，再截断到该维度的预算。
        selected = list(dict.fromkeys([
            *[c for c in ranked if _explicit_match(c, query)], *preferred,
        ]))[:constants.MULTI_PAPER_CONTEXT_PER_PAPER]
    
        
        evidence.update((c.chunk_id, c) for c in selected)
        # 离线时为每个维度取首个明确命中正文词项的片段。
        match = next((c for c in selected if _explicit_match(c, query)), None)
        # 研究问题和架构允许退回优先章节；其他维度缺少明确命中时留空。
        if match is None and key in {"problem", "architecture"}:
            match = next((c for c in selected if c.kind in kinds), None)
        # 摘录保留维度键及原片段，便于对照表分栏与引用定位。
        if match:
            fallback.append(_claim_from_excerpt(key, match))
    # 将所有允许的维度键及其名称交给模型，并要求省略证据缺失的字段。
    
    instruction = (
        "提取单篇论文的可核实信息，为多论文对照构建表格。需明确记录适用条件、指标和值。"
        "只写原文明确支持的结论，证据缺失的字段省略。不要推测论文的优点、缺点或实验数据。类别："
        + "、".join(f"{key} ({spec[0]})" for key, spec in DIMENSIONS.items())
    )
    # _read 负责生成并校验引文。generate 可注入替代生成器，以便测试模型输出。
    return _read(instruction, list(evidence.values()), set(DIMENSIONS), fallback, generate)


def answer_studies(studies: list[Study], question: str, path: Path, generate=None, *,
                   supplement: bool = False) -> ReadingResult:
    """根据用户问题，从所选论文中检索证据并生成带引用的跨论文回答。
       默认使用 BM25 和向量混合检索，按最终候选顺序选取证据，并限制每篇论文的入选片段数。
       开启补证时，优先选用逐篇 BM25 召回的片段，再用全局混合检索结果补充。

    参数
        studies：批准使用的论文列表。
        question：本次用户问题。
        path：Chroma 索引目录。
        generate：可替换的结构化生成器。
        supplement：是否增加逐论文的证据候选。

    返回用选定论文支撑的 ReadingResult。
    """
    # 用片段所属语料的 paper_id 建索引，使正文或摘要片段都能还原到所选论文。
    corpora = {paper.paper_id: (study, paper) for study in studies for paper in [study.corpus()]}
    
    # 把所选论文的片段交给同一次检索；参考文献会在混合检索入口排除。
    corpus = tuple(c for _, paper in corpora.values() for c in paper.chunks)
    
    # path 指向本地 Chroma 目录。混合检索融合 BM25 和向量命中，并尝试 BGE 重排。
    # [2026-12-10 · 2026-12-10-1840-research-chat] 混合排序先用本轮问题，生成时再携带历史。
    # hybrid = hybrid_retrieve(corpus, question, path)
    current, _, background = question.partition(constants.CHAT_CONTEXT_SEPARATOR)
    hybrid = hybrid_retrieve(corpus, current, path)
    if background and not hybrid.chunks:
        hybrid = hybrid_retrieve(corpus, question, path)
    
    # quota 从每篇零条开始计数，evidence 按混合检索给出的排序接收片段。
    quota = defaultdict(int)
    evidence = []
    
    # for chunk in hybrid.chunks:
    candidates = hybrid.chunks
    if supplement:
        local = [
            # [2026-12-10 · 2026-12-10-1840-research-chat] 逐篇补证同样优先当前问题。
            # retrieve_paper(paper, question, limit=constants.DOCUMENT_SUPPLEMENT_TOP_K)
            retrieve_paper(paper, current, limit=constants.DOCUMENT_SUPPLEMENT_TOP_K)
            for _, paper in corpora.values()
        ]
        candidates = tuple(dict.fromkeys([*(chunk for hits in local for chunk in hits), *hybrid.chunks]))
    
    for chunk in candidates:
        # 某篇论文达到配额后跳过它的后续片段，为其他论文留出证据空间。
        if quota[chunk.paper_id] < constants.MULTI_PAPER_CONTEXT_PER_PAPER:
            evidence.append(chunk)
            # 仅在片段入选时扣除这篇论文的剩余名额。
            quota[chunk.paper_id] += 1
    # 把语料 ID 映射为可读标题，便于模型区分片段分别来自哪篇论文。
    names = {key: study.paper.title for key, (study, _) in corpora.items()}
    # 限制结论类别为 answer，并要求每条陈述由对应论文的引文支持。
    # 模型不可用时，_read 可返回同一批候选的原文摘录。
    result = _read(
        "对照不同论文回答问题。category 用 answer。每条结论只陈述其引用的那篇论文的事实，"
        "跨论文差异拆为逐篇陈述。比较指标时附上各自的数据集或实验条件；没有证据则省略。"
        "证据的 paper_id 对应以下论文标题：" + json.dumps(names, ensure_ascii=False) + "\n问题：" + question,
        evidence, {"answer"}, [_claim_from_excerpt("answer", c) for c in evidence], generate,
    )
    # 保留召回、重排和生成环节的可用提示，过滤空值后统一展示。
    notice = " ".join(filter(None, [*hybrid.notices, result.notice])) or None
    # 复用已经核验的结论及其片段，只更新提示文本。
    return ReadingResult(result.claims, notice)


def comparison_row(study: Study, result: ReadingResult) -> dict:
    """
    将study：被分析论文及附件来源。result：该论文可显示的结论和提示。转为可 checkpoint 的 JSON 数据，保留全部引用和附件键。
    返回按对照维度分组的普通字典，可保存至检查点。
    """
    # 预建全部维度的空列表，让缺少证据的维度也保留在表格结构中。
    by_category = {key: [] for key in DIMENSIONS}
    for claim in result.claims:
        # 按类别放入对应单元格，并把结论和嵌套片段转换为普通字典供 SQLite 检查点保存。
        by_category[claim.category].append(asdict(claim))
    # 论文元数据用 JSON 模式导出；附件键供界面按引文页码读取正确的本地 PDF。
    # 同时保留全文读取、分析提示，并根据实际语料页数区分全文证据和摘要证据。
    return {"paper": study.paper.model_dump(mode="json"), 
            "pdf_key": study.pdf_key,
            "claims": by_category, 
            "notice": " ".join(filter(None, (study.notice, result.notice))),
            "scope": "PDF 全文" if study.corpus().page_count else "摘要"}

