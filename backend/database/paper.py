"""检索结果与 SQLite 收藏共享的论文模型。

模块职责
    定义一篇学术论文可共享的元数据、来源链接和版本标识。
"""

from pydantic import BaseModel, Field


class Paper(BaseModel):
    """论文的描述信息、各学术来源共享的数据结构，允许缺失元数据。
    包含paper_id、title、abstract、authors、year、doi等等论文信息

    构造参数与字段
        标识包括 paper_id、doi、arxiv_id、pmid；作者、年份、刊物、引用次数及开放链接允许缺省。sources 保留贡献数据源。

    构造结果
        Paper 类型的实例。
    """

    # 论文在项目中的记录标识，通常由数据源前缀和该来源的记录 ID 组成。
    paper_id: str
    
    # 论文的标题。
    title: str
   
    # 数据源提供的论文摘要，缺失时为 None。
    abstract: str | None = None
   
    # 数据源提供的作者姓名列表，按原有顺序保存。
    authors: list[str] = Field(default_factory=list)
    
    # 论文的发表年份，未知时为 None。
    year: int | None = None
    
    # 论文的数字对象标识符（DOI），如 10.1234/example。
    doi: str | None = None
    
    # 论文在 arXiv 上的记录编号。
    arxiv_id: str | None = None
    
    # 论文在 PubMed 上的记录编号（PMID）。
    pmid: str | None = None
   
    # 论文发表的期刊、会议或其他出版渠道名称。
    venue: str | None = None
    
    # 数据源报告的被引次数，合并多个来源时取已知次数的最大值。
    citation_count: int | None = None
    
    # 提供该论文记录的检索来源列表，合并时保留各个来源。
    sources: list[str]
    
    # 论文详情页的网址。
    paper_url: str | None = None
   
    # 数据源提供的开放获取 PDF 链接，缺失时为 None。
    pdf_url: str | None = None
    
    # 开放获取状态：True 表示开放获取，False 表示非开放获取，None 表示未知。
    is_open_access: bool | None = None
