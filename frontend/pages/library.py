"""按项目查看 SQLite 收藏。

模块职责
    按研究项目浏览本地已收藏论文。
"""

import streamlit as st
import pymupdf
import re

from backend.tools.paper_documents import PaperDocuments

from frontend.components.paper_card import show_paper


def show_library(library):
    """列出有收藏的项目并显示当前项目的论文。

    参数
        library：本地论文收藏服务。

    返回
        None。渲染已有项目和收藏论文。
    """
    projects = library.projects()
    if projects:
        selected = st.selectbox("查看项目", projects)
        for index, paper in enumerate(library.papers(selected)):
            show_paper(paper, f"project_{index}")
    else:
        st.info("在检索结果中输入项目名，然后将论文加入项目。")

    documents = PaperDocuments(library.path.parent / "uploads")
    keys = sorted(p.stem for p in documents.root.glob("*.pdf") if re.fullmatch(r"[0-9a-f]{64}", p.stem))
    if keys:
        st.subheader("本地 PDF 管理")
        key = st.selectbox("选择要删除的本地 PDF", keys, index=None)
        if key:
            try:
                with pymupdf.open(documents.root / f"{key}.pdf") as pdf:
                    lines = pdf[0].get_text().strip().splitlines() if len(pdf) else []
                    st.write(pdf.metadata.get("title") or next(iter(lines), "无标题 PDF"))
            except Exception:
                st.warning("无法预览标题，请核对文件标识。")
            confirmed = st.checkbox("确认删除该 PDF 及其全文索引，所有任务共享的附件都将失效", key=f"confirm:{key}")
            if st.button("删除本地论文", disabled=not confirmed, key=f"delete:{key}"):
                try:
                    documents.delete(key)
                except Exception as exc:
                    st.error(f"删除未完成，可重试。{exc}")
                else:
                    st.rerun()
