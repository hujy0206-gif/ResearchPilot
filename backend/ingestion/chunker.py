"""论文片段chunk定义
(论文id,chunkid,章节标题,章节类别,起始页码,结束页码,片段类型(文本,表格),正文,来源标识)
和段落拆分函数
生成单篇论文的带章节和物理页码的证据片段。

模块职责
    将段落切成有界文本片段，定义下游可按物理页和章节引用的 PaperChunk。
"""

from dataclasses import dataclass
import re

from backend.core import constants


@dataclass(frozen=True)
class PaperChunk:
    """用于检索和引用定位的不可变论文片段。
    构造参数与字段
        paper_id、chunk_id 唯一标识证据；section、kind 描述章节；page_start、page_end、chunk_type、content、source 描述页码、内容与范围。
    构造结果
        PaperChunk 类型的实例。
    """

    paper_id: str  # 所属论文标识，限定单篇检索范围。
    chunk_id: str  # 证据标识，用于将模型引用映射回原文片段。
    section: str  # 用于展示的原始章节标题。
    kind: str  # 归一化的章节类别，用于筛选正文及组织分析。
    page_start: int  # 起始物理页码，从 PDF 首页算第 1 页。
    page_end: int  # 结束物理页码，含该页。当前 PDF 解析器按单页生成片段。
    chunk_type: str  # 片段类型，用于区分正文和表格。
    content: str  # 提取后的正文或表格文本，用于检索与引文核验。
    source: str = "uploaded_pdf"  # 来源标识，当前默认来自上传的 PDF。



def split_paragraph(paragraph: str, limit: int = constants.PDF_CHUNK_MAX_CHARS) -> list[str]:

    """将单个段落切为按原顺序排列的非空文本片段。
    limit 为正整数，按 Python 字符数计量。空白段落返回空列表。
    优先保留完整句子，只有单句超限时才按词界或字符边界切开。
    参数
        paragraph：待切分的正文。
        limit：单个片段允许的最大字符数。
    返回
        维持原顺序的非空片段列表。
    """
    # 将段落按分隔符拆成sentences中文句末允许任意空白，英文句末要求后跟一个空白。
    sentences = re.split(r"(?<=[。！？])\s*|(?<=[.!?])\s+", paragraph.strip())

    #chunks：已经切好的片段    current：当前正在切的片段
    chunks, current = [], ""

    for sentence in filter(None, sentences):
        
        # 合并相邻句子时会补一个空格，所以要+1
        if current and len(current) + len(sentence) + 1 > limit:
            chunks.append(current)
            current = ""
        # 只要len超过本轮处理上限，就继续处理剩余数据。
        while len(sentence) > limit:

            boundary = sentence.rfind(" ", 0, limit + 1)#从右往左找最后一个空格
            boundary = boundary if boundary >= limit // 2 else limit
            # 如果找到的空格位置在后半段（>= limit // 2），就用这个空格位置切；
            # 否则认为空格太靠前，不适合作为切点，直接按 limit 长度硬切。
            chunks.append(sentence[:boundary])
            sentence = sentence[boundary:].lstrip()
       
        current = " ".join(filter(None, (current, sentence)))
    if current:
        chunks.append(current)
    return chunks
