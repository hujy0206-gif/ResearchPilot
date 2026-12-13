"""可复用的论文详情卡。

模块职责
    在检索结果和收藏视图共享论文元数据展示。
"""

import streamlit as st


def show_paper(paper, key, library=None, project=None):
    """显示元数据和安全链接，并可将当前结果加入指定项目。

    参数
        paper：要展示的标准论文。
        key：收藏按钮的唯一控件键。
        library：可选的收藏服务。
        project：可选的收藏目标项目。

    返回
        None。用户确认时可写入本地收藏。
    """
    with st.expander(paper.title):
        st.write(" · ".join([str(paper.year or "年份未知"), paper.venue or "刊物未知", *paper.sources]))
        st.text("作者：" + (", ".join(paper.authors) or "未知"))
        if paper.doi:
            st.text(f"DOI：{paper.doi}")
        if paper.citation_count is not None:
            st.text(f"引用次数：{paper.citation_count}")
        st.text(paper.abstract or "暂无摘要")
        if paper.paper_url:
            st.link_button("打开论文页面", paper.paper_url)
        if paper.pdf_url:
            st.link_button("打开开放获取 PDF", paper.pdf_url)
        if library and project and st.button("加入研究项目", key=key):
            library.save(project, paper)
            st.success(f"已保存到项目「{project}」")
