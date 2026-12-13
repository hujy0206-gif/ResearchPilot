"""从论文正文识别常见的中英文标题与小节。

模块职责
    识别常用章节类别并拆出同行摘要，用于组织解析后的证据。
"""

import re

from backend.core import constants

_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?\s+|[IVX]+[.)]\s+|[一二三四五六七八九十]+[、.]\s*)")
_HEADINGS = {
    "abstract": "abstract", "摘要": "abstract",
    "introduction": "introduction", "引言": "introduction", "绪论": "introduction",
    "related work": "related", "background": "related", "相关工作": "related",
    "method": "methods", "methods": "methods", "methodology": "methods", "materials and methods": "methods",
    "proposed method": "methods", "方法": "methods", "研究方法": "methods", "材料与方法": "methods",
    "experiments": "experiments", "experimental setup": "experiments", "evaluation": "experiments",
    "results": "experiments", "results and discussion": "experiments", "实验": "experiments",
    "实验设置": "experiments", "实验结果": "experiments", "结果": "experiments",
    "discussion": "discussion", "limitations": "limitations", "讨论": "discussion", "局限性": "limitations",
    "conclusion": "conclusion", "conclusions": "conclusion", "conclusion and future work": "conclusion",
    "结论": "conclusion", "总结": "conclusion", "references": "references", "bibliography": "references",
    "参考文献": "references", "appendix": "appendix", "附录": "appendix",
}


def section_kind(heading: str) -> str | None:
    """去除章节编号，返回可用于检索和组织分析的章节类型。

    参数
        heading：可能带数字编号的章节标题。

    返回
        标准章节类别；无法识别时为 None。
    """
    return _HEADINGS.get(_NUMBER.sub("", heading.strip()).strip(" :.：").casefold())
    # _HEADINGS.get(...)：查标准章节类型；查不到时返回 None。

def heading_at(line: str, outline: set[str], styled: bool) -> tuple[str, str, str] | None:
    """识别独立标题和同行摘要，返回标题、类型及紧跟标题的内容。
    outline和styled由调用方传入

    参数
        line：清理后的文本行。
        outline：已知书签标题集合。
        styled：版式是否像标题。

    返回
        标题、章节类别和同行正文的三元组，非标题返回 None。
    """
    
    parts = re.match(r"^(Abstract|摘要)\s*[:：—–.]\s*(.+)$", line, re.I)
    
    # 如果匹配到同行摘要，返回：原标题词、类型 "abstract"、同行摘要内容。
    if parts:
        return parts[1], "abstract", parts[2]
    #行太长时不作为独立标题
    if len(line) > constants.PDF_HEADING_MAX_CHARS:
        return None
    
    kind = section_kind(line)
    if kind:
        return line, kind, ""
    if line.casefold() in outline or (styled and _NUMBER.match(line) and not line.endswith((".", "。"))):
        return line, "", ""
    return None
