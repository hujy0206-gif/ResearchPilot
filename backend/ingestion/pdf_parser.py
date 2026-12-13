"""使用 PyMuPDF 提取学术 PDF 的正文、章节、表格及原页预览。
文本chunk由split_paragraph实现
表格chunk通常为一行

模块职责
    用 PyMuPDF 从字节提取标题、摘要、章节、表格及引用位置，也可渲染单个物理页。
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import pymupdf

from backend.core import constants

from backend.ingestion.chunker import PaperChunk, split_paragraph
from backend.ingestion.section_parser import heading_at

MAX_PDF_MB = constants.MAX_PDF_MB

MAX_PDF_PAGES = constants.MAX_PDF_PAGES

MAX_TEXT_CHARS = constants.PDF_MAX_TEXT_CHARS


class PDFReadError(ValueError):
    """可向用户直接展示的 PDF 读取错误。

    构造参数与字段
        使用标准 ValueError 构造方式，以提示文本说明错误。

    构造结果
        PDFReadError 类型的实例。
    """


@dataclass(frozen=True)    #冻结数据类，实例不可变
class PaperTable:
    """#从PDF中提取的表格
    页码    章节名     表格行

    构造参数与字段
        page 是物理页，section 是所属章节，rows 是按原顺序保留的单元格行。

    构造结果
        PaperTable 类型的实例。
    """
    page: int
    section: str
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class ParsedPaper:    
    """解析完全的论文
    包含论文ID(内容哈希生成) 标题  摘要   页数  文本chunk元组和表格chunk元组 以及警告元组

    构造参数与字段
        paper_id 是内容标识，title、abstract、page_count 描述结构，chunks、tables 与 warnings 保存证据和解析提示。

    构造结果
        ParsedPaper 类型的实例。
    """
    paper_id: str# 论文唯一 ID（内容 SHA-256）
    title: str
    abstract: str
    page_count: int
    chunks: tuple[PaperChunk, ...]
    tables: tuple[PaperTable, ...]
    warnings: tuple[str, ...]


def _text_blocks(page):
    """返回按阅读顺序排序的文字块，
    利用跨栏块作为分隔，避免把左右栏逐行交错。
    PDF阅读顺序：先读完左栏从上到下，再读右栏从上到下。

    参数
        page：当前 PyMuPDF 页。

    返回
        排除非文本块并按推断阅读顺序排列的文本块。
    """
    
    blocks = [block for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]#获取页面中所有块
              if block.get("lines")]#仅保留包含文本的块
    middle, gap = page.rect.width / 2, page.rect.width * constants.PDF_COLUMN_GAP_RATIO#页面中线和容差间隙

    #左右边界
    left = [b for b in blocks if b["bbox"][2] <= middle + gap]
    right = [b for b in blocks if b["bbox"][0] >= middle - gap and b not in left]
    #先按上边界再按左右边界
    vertical = lambda block: (block["bbox"][1], block["bbox"][0])
    
    if min(len(left), len(right)) < constants.PDF_MIN_BLOCKS_PER_COLUMN:#左右块不足，判定为单栏
        return sorted(blocks, key=vertical)
   
   #跨栏块按纵向排序
    wide = sorted((b for b in blocks if b not in left and b not in right), key=vertical)
   
    ordered, low = [], -1.0
    # 跨栏块把页面分成上下几个区域。每个区域先读左栏再读右栏，最后接上跨栏块。
    for divider in [*wide, None]:
        high = divider["bbox"][1] if divider else float("inf")
        for column in (left, right):
            ordered.extend(sorted((b for b in column if low <= b["bbox"][1] < high), key=vertical))
        if divider:
            ordered.append(divider)
        low = high
    return ordered


def _lines(block):
    """逐行产出block中文本,和该行最大字号和粗体信息，用于区分标题与正文。

    参数
        block：含字体和边界信息的原始文本块。

    返回
        逐行生成文本、字号和是否粗体的元组。
    """
    for line in block["lines"]:
        spans = line["spans"]
        text = "".join(span["text"] for span in spans).strip()
        if text:
            yield text, max(span["size"] for span in spans), any(span["flags"] & 16 for span in spans)
           #逐行产出文本   该行最大字号和是否有span粗体

def _title(document, blocks, filename):
    """优先选取有效的文档标题，否则回退到首页字号最大的字块和文件名。
    document：已经打开的PDF对象
    block：首页的文本块列表
    file：文件名

    参数
        document：打开的 PDF。
        blocks：首页文本块。
        filename：用于最后回退的文件名。

    返回
        元数据或首页候选标题，没有可靠候选时使用文件名。
    """
    title = (document.metadata.get("title") or "").strip()
    if title and not re.search(r"^(?:untitled|microsoft word|latex)", title, re.I):
        return title
    candidates = [list(_lines(b)) for b in blocks if b["bbox"][1] < document[0].rect.height * constants.PDF_TITLE_REGION_RATIO]
    candidates = [lines for lines in candidates if lines and len(lines[0][0]) >= constants.PDF_TITLE_MIN_CHARS
                  and not heading_at(lines[0][0], set(), False)]
    if candidates:
        biggest = max(candidates, key=lambda lines: max(size for _, size, _ in lines))
        size = max(size for _, size, _ in biggest)
        return " ".join(text for text, height, _ in biggest if height >= size * constants.PDF_TITLE_FONT_RATIO)
    return Path(filename).stem or "未命名论文"


def parse_pdf(data: bytes, filename: str) -> ParsedPaper:
    #PDF解析
    """解析一份 PDF,不写磁盘。非法、加密和超限输入抛出 PDFReadError。
    输入PDF字节流和文件名，输出ParsedPaper对象。
     包含论文ID(内容哈希生成) 标题、摘要、页数、文本chunk元组和表格chunk元组、以及警告元组

    参数
        data：原始 PDF 字节。
        filename：原文件名，用于标题回退。

    返回
        含标题、章节、片段、表格、页数及提示的 ParsedPaper。非法或超限文件抛出 PDFReadError。
    """
   
    if (not data or len(data) > MAX_PDF_MB * constants.BYTES_PER_MIB
            or b"%PDF-" not in data[:constants.PDF_HEADER_SCAN_BYTES]):
        raise PDFReadError(f"请选择 {MAX_PDF_MB} MB 以内的有效 PDF。")
   
    paper_id = sha256(data).hexdigest()#计算内容哈希作为paper_id
    chunks, tables, warnings, empty_pages, table_errors = [], [], [], [], []
    section, kind, total = "首页", "front", 0

    def add(text, page, chunk_type="text"):#将文本片段添加入chunks
        # PDF 物理页号从 1 开始。每个片段仅引用它实际所在的页面。
        """提供 add 的PDF 解析入口。

        参数
            text：新证据片段内容。
            page：当前物理页。
            chunk_type：正文或表格等来源类型。

        返回
            None。将附有当前章节与页码的片段追加到解析列表。
        """

        chunks.append(PaperChunk(paper_id, f"{paper_id[:16]}-{len(chunks) + 1:04}",
                                 section, kind, page, page, chunk_type, text))

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:#从内存流打开PDF
            
            if doc.needs_pass:
                raise PDFReadError("PDF 需要密码。请上传可以直接打开的 PDF。")
            if not 0 < doc.page_count <= MAX_PDF_PAGES:
                raise PDFReadError(f"PDF 必须包含 1–{MAX_PDF_PAGES} 页。")
            
            first = _text_blocks(doc[0])
            title = _title(doc, first, filename)
            outline = {label.strip().casefold() for _, label, _ in doc.get_toc()}
            #outline收集书签标题

            for number, page in enumerate(doc, start=1):#逐页遍历
                blocks = first if number == 1 else _text_blocks(page)#首页复用已解析块，其页调用函数
               
                if not blocks:#无文本块，记录并跳过
                    empty_pages.append(number)
                    continue
               
                #正文基准字号统计，统计字号，每个字号按文本长度加权
                sizes = Counter(round(size) for block in blocks for text, size, _ in _lines(block)
                                for _ in range(min(len(text), constants.PDF_BODY_FONT_WEIGHT_MAX_CHARS)))
                body_size = sizes.most_common(1)[0][0] if sizes else constants.PDF_DEFAULT_BODY_FONT_SIZE
                
                headings = [(0.0, section, kind)]#记录本页标题位置，初始为当前章节
                for block in blocks:#逐块逐行处理
                    paragraph = []
                    for line, size, bold in _lines(block):
                    # 1.跳过页码    
                        if re.fullmatch(r"\d+", line) and (
                            block["bbox"][1] < constants.PDF_PAGE_NUMBER_MARGIN_POINTS
                            or block["bbox"][3] > page.rect.height - constants.PDF_PAGE_NUMBER_MARGIN_POINTS
                        ):
                            continue
                    # 2. 统计字符数，超出上限报错    
                        total += len(line)
                        if total > MAX_TEXT_CHARS:
                            raise PDFReadError("PDF 提取出的正文超出处理上限。请分卷上传。")
                        heading = heading_at(line, outline, bold or size >= body_size + constants.PDF_HEADING_FONT_DELTA_POINTS)
                        if heading:#当页是标题，输出之前缓存段落，并添加入chunks
                            for text in split_paragraph(" ".join(paragraph)):
                                add(text, number)
                            paragraph.clear()
                            # 解包标题信息：章节名、类别、行内标题
                            section, category, inline = heading
                            #更新类型
                            kind = category or (kind if kind not in {"front", "abstract", "references"} else "body")
                            #记录标题位置供表格定位                       
                            headings.append((block["bbox"][1], section, kind))

                            if inline:#若标题行有正文，将其作为段落起始
                                paragraph.append(inline)
                        else:
                            paragraph.append(line)
                    for text in split_paragraph(" ".join(paragraph)):
                        add(text, number)
                page_section = (section, kind)#保存本页结束时的章节状态
               
                # 3.表格记录 
                # 用 headings 中位置最接近且位于表格上方的标题确定
                # section每个数据行生成一个片段，都带上前缀"表头：…"，避免检索时指标与单元格错配
                try:
                    for table in page.find_tables().tables:
                        rows = tuple(tuple(" ".join((cell or "").split()) for cell in row)
                                     for row in table.extract())
                        if not rows or not any(any(row) for row in rows):
                            continue
                        _, section, kind = max((h for h in headings if h[0] <= table.bbox[1]),
                                               key=lambda h: h[0])
                        tables.append(PaperTable(number, section, rows))
                        labeled_rows = [f"表头：{' | '.join(rows[0])}"]
                        labeled_rows.extend(" | ".join(row) for row in rows[1:])
                        # 每个表格片段都重复表头，避免检索将指标和单元格错配。
                        for row in (labeled_rows[1:] or [""]):
                            add((labeled_rows[0] + "\n" + row).strip(), number, "table")
                except (RuntimeError, ValueError, IndexError):
                    table_errors.append(number)
                # 表格引用已记下所属章节，恢复页末正文章节，让下一页从正确的位置接续。
                finally:
                    section, kind = page_section
            page_count = doc.page_count
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise PDFReadError("PDF 损坏或无法读取。请重新导出文件后上传。") from exc
    if empty_pages:
        warnings.append(f"以下物理页无可提取的文本，可能需要 OCR：{', '.join(map(str, empty_pages))}。")
    if table_errors:
        warnings.append(f"以下物理页的表格解析失败：{', '.join(map(str, table_errors))}。")
    abstract = "\n".join(c.content for c in chunks if c.kind == "abstract" and c.chunk_type == "text")
    return ParsedPaper(paper_id, title, abstract, page_count, tuple(chunks), tuple(tables), tuple(warnings))


def render_pdf_page(data: bytes, page_number: int) -> bytes:
    """将指定的 1 基物理页渲染为受限尺寸的 PNG，用于核对原文。

    参数
        data：原始 PDF 字节。
        page_number：从 1 起算的物理页码。

    返回
        限制尺寸后的 PNG 字节。物理页码越界时抛出 PDFReadError。
    """
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if not 1 <= page_number <= doc.page_count:
            raise PDFReadError("引用页码超出 PDF 页数。")
        page = doc[page_number - 1]
        # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
        # scale = min(2, 1400 / max(page.rect.width, page.rect.height))
        scale = min(constants.PDF_PREVIEW_MAX_SCALE,
                    constants.PDF_PREVIEW_MAX_SIDE_PIXELS / max(page.rect.width, page.rect.height))
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
