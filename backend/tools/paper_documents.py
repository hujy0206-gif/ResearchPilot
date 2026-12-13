"""工作流论文附件的本地持久化
和arXiv PDF 获取（从paper元数据读取id，后抓取全文）下载到本地，并返回解析后的PDF。

模块职责
    校验、保存和读取 PDF，按稳定内容键向任务恢复和引用预览提供源文件。
"""

from hashlib import sha256
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import httpx

from backend.core import constants
from backend.data_sources.arxiv import normalize_arxiv_id
from backend.database.paper import Paper
from backend.ingestion.pdf_parser import PDFReadError, ParsedPaper, parse_pdf

_KEY = re.compile(r"[0-9a-f]{64}")   #合法内容键必须是 64 位小写十六进制


def describe_upload(parsed: ParsedPaper) -> dict:
    """把已校验的 PDF 映射为检查点附件，用内容哈希追溯原文件。

    参数
        parsed：解析并保存的用户 PDF。

    返回
        带论文元数据和内容哈希键的任务附件字典。
    """
    paper = Paper(paper_id=f"upload:{parsed.paper_id}", title=parsed.title,
                  abstract=parsed.abstract or None, sources=["用户上传"])
    return {"paper": paper.model_dump(mode="json"), "pdf_key": parsed.paper_id}


class PaperDocuments:
    """按内容哈希存储文件，审批与 checkpoint 只传该键。
    实现PDF原子写入, 按key读取文件, 和给定ID从arxiv读取全文

    构造参数与字段
        root 是附件存放目录。save 验证并保存字节，read 按哈希找回，fetch_arxiv 按公开链接取预印本。

    构造结果
        PaperDocuments 类型的实例。
    """

    def __init__(self, root: Path):
        """初始化此对象并确定后续调用的依赖。

        参数
            root：保存上传件与开放 PDF 的目录。

        返回
            None。构造函数只记录存放路径。
        """

        self.root = root

    def save(self, data: bytes, filename: str) -> ParsedPaper:
        """验证PDF后原子写入PDF,使用paperid作为磁盘路径,而不是用户提供的文件名，防止恶意注入。

        参数
            data：待验证的 PDF 字节。
            filename：用于提取标题回退的文件名。

        返回
            ParsedPaper。校验通过后原子保存文件。
        """
        paper = parse_pdf(data, filename)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{paper.paper_id}.pdf"
        if not path.is_file():  #该任务尚未保存
            pending = NamedTemporaryFile(dir=self.root, suffix=".part", delete=False)
            #在同一个保存目录创建临时文件
            temp = Path(pending.name)
            try:
                with pending:
                    pending.write(data)
                temp.replace(path) # 原子最终命名  保证原子性
            finally:
                temp.unlink(missing_ok=True)  #  删除残留文件
        return paper

    def delete(self, key: str) -> None:
        """明确删除本地 PDF，先清理索引。清理失败时保留附件供重试。"""
        from backend.retrieval.vector_store import delete_paper_index

        if not _KEY.fullmatch(key):
            raise PDFReadError("无效的 PDF 附件 ID。")
        index = self.root.parent / "chroma"
        delete_paper_index(index, key)
        delete_paper_index(index, f"abstract:upload:{key}")
        (self.root / f"{key}.pdf").unlink(missing_ok=True)

    def read(self, key: str) -> bytes:
        """读取内容键有效的和上传长度未超过上限的本地文件，验证文件内容与键一致。返回读取的文件字节。
        不一致返回PDFReadError

        参数
            key：保存 PDF 时生成的 SHA-256 内容键。

        返回
            通过大小及哈希验证的 PDF 字节。
        """
        
        if not _KEY.fullmatch(key): # 无效内容键
            raise PDFReadError("无效的 PDF 附件 ID。")
        
        path = self.root / f"{key}.pdf"
        
        with path.open("rb") as file:
            limit = constants.MAX_PDF_MB * constants.BYTES_PER_MIB
            data = file.read(limit + 1)# 多读一字节，检索是否超限
        if len(data) > limit or sha256(data).hexdigest() != key: # 超限或者内容哈希与键不服
            raise PDFReadError("PDF 附件长度超出上限或者与保存的版本不一致。")
        return data

    def fetch_arxiv(self, paper: Paper) -> ParsedPaper | None:
        
        """使用给定ID从固定 arXiv HTTPS 端点获取全文。保存获取的全文到本地。并返回解析后的paper

        参数
            paper：带有 arXiv ID 与版本信息的论文记录。

        返回
            下载并解析的 ParsedPaper。无可用预印本时为 None。
        """
        
        identifier = normalize_arxiv_id(paper.arxiv_id)
        if not identifier: # ID非法，放弃抓取
            return None
        if paper.doi and not paper.doi.casefold().startswith("10.48550/arxiv."):
            # 正式版不可直接用同 ID 的 arXiv 预印本当作它的全文。
            return None
        version = urlsplit(paper.pdf_url or "").path.removeprefix("/pdf/")
        # 从 pdf_url 路径提取版本段（如 "2401.12345v2"）
        if normalize_arxiv_id(version) != identifier:
            version = identifier
        url = f"https://arxiv.org/pdf/{version}"
        limit = constants.MAX_PDF_MB * constants.BYTES_PER_MIB
        content = bytearray()
        with httpx.stream("GET", url, timeout=constants.READER_TIMEOUT_SECONDS, follow_redirects=False) as response:
            # 提前拦截非成功的 HTTP 状态，避免误把错误正文视为记录。
            response.raise_for_status()
            if int(response.headers.get("content-length", "0")) > limit:
                raise PDFReadError("arXiv PDF 超出大小上限。")
            for block in response.iter_bytes():
                content.extend(block)
                if len(content) > limit:
                    raise PDFReadError("arXiv PDF 超出大小上限。")
        return self.save(bytes(content), paper.title)
