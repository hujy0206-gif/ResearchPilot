"""渲染多论文对照表、跨论文问答和带来源的证据。

模块职责
    渲染 F03 对照和跨文问答的证据、来源及原页预览。
"""

from dataclasses import asdict
from pathlib import Path

import streamlit as st

from backend.agent.nodes.document_task import load_reading
from backend.core import constants
from backend.database.checkpoint import ResearchTasks
from backend.ingestion.pdf_parser import PDFReadError, render_pdf_page
# [2026-12-09 · 2026-12-09-1637-integrate-p1] 多论文问答统一走 F03 图。
# from backend.agent.graph import load_study
# from backend.tools.comparison import DIMENSIONS, answer_studies
from backend.tools.comparison import DIMENSIONS
from backend.tools.paper_documents import PaperDocuments, describe_upload
from frontend.components.agent_task import (
    active_snapshot, show_document_approval, show_document_status, show_recovery, show_retry, start_task,
)


def save_uploads(files, documents: PaperDocuments) -> list[dict]:
    """将用户上传的独立论文转换为工作流可引用的附件记录。

    参数
        files：Streamlit 上传文件序列。
        documents：附件保存服务。

    返回
        按内容哈希去重的任务附件字典列表。
    """
    if len(files) > constants.COMPARISON_MAX_PAPERS:
        raise ValueError(f"单次最多上传 {constants.COMPARISON_MAX_PAPERS} 篇。")
    candidates = {}
    for file in files:
        parsed = documents.save(file.getvalue(), file.name)
        # paper = Paper(paper_id=f"upload:{parsed.paper_id}", title=parsed.title,
        #               abstract=parsed.abstract or None, sources=["用户上传"])
        # candidates[parsed.paper_id] = {"paper": paper.model_dump(mode="json"), "pdf_key": parsed.paper_id}
        candidates[parsed.paper_id] = describe_upload(parsed)
    return list(candidates.values())


def _show_evidence(claim: dict, row: dict, prefix: str, index: int) -> None:
    """引用由解析数据提供页与章节；摘要仅展示其来源链接。

    参数
        claim：带原文与片段的结论。
        row：论文数据及 PDF 键。
        prefix：控件与预览状态的前缀。
        index：当前证据编号。

    返回
        None。能定位原页时可写入预览状态。
    """
    chunk = claim["chunk"]
    if claim["statement"]:
        st.text(claim["statement"])
    st.text(claim["quote"])
    page = chunk["page_start"]
    # 同时有物理页码和本地 PDF 才能打开原页，其余证据显示可用的来源信息。
    if page and row.get("pdf_key"):
        if st.button(f"查看 PDF 第 {page} 页 · {chunk['section']}", key=f"{prefix}:cite:{index}"):
            st.session_state[f"{prefix}:preview"] = (row["pdf_key"], page)
    else:
        st.caption(f"来源 · {chunk['section']}")
        if row["paper"].get("paper_url"):
            st.link_button("打开论文来源", row["paper"]["paper_url"])


def _show_preview(documents: PaperDocuments, prefix: str) -> None:
    """渲染当前引用指向的物理页，附件不可访问时保留文字证据。

    参数
        documents：本地 PDF 附件服务。
        prefix：关联预览页的会话前缀。

    返回
        None。渲染选中的 PDF 物理页或显示失败提示。
    """
    locator = st.session_state.get(f"{prefix}:preview")
    if locator:
        key, number = locator
        try:
            st.image(render_pdf_page(documents.read(key), number), caption=f"PDF 第 {number} 页")
        except (PDFReadError, OSError, RuntimeError):
            st.warning("无法打开该引用的原始 PDF 页。")


def show_comparison_results(rows: list[dict], data_dir: Path, prefix: str) -> None:
    """用同一结构显示工作流或手工多论文任务的结果。

    参数
        rows：结构化对照与证据行。
        data_dir：本地任务及附件父目录。
        prefix：当前页面控件命名空间。

    返回
        None。展示表格、相关证据和跨论文问答入口。
    """
    documents = PaperDocuments(data_dir / "uploads")
    st.subheader("结构化对照" if len(rows) > 1 else "论文分析")
    table = []
    for row in rows:
        cells = {"论文": row["paper"]["title"], "证据范围": row["scope"]}
        for key, (label, _, _) in DIMENSIONS.items():
            claims = row["claims"][key]
            cells[label] = "\n".join(
                (claim["statement"] or claim["quote"]) + (
                    f" [PDF p.{claim['chunk']['page_start']}]" if claim["chunk"]["page_start"]
                    else " [摘要]"
                ) for claim in claims
            ) or "证据不足"
        table.append(cells)
    st.dataframe(table, hide_index=True)
    for index, row in enumerate(rows):
        with st.expander(f"证据 · {row['paper']['title']}"):
            if row["notice"]:
                st.caption(row["notice"])
            for key, (label, _, _) in DIMENSIONS.items():
                for number, claim in enumerate(row["claims"][key]):
                    st.caption(label)
                    _show_evidence(claim, row, f"{prefix}:{index}:{key}", number)
                    citation = st.session_state.get(f"{prefix}:{index}:{key}:preview")
                    if citation:
                        st.session_state[f"{prefix}:preview"] = citation
                        del st.session_state[f"{prefix}:{index}:{key}:preview"]
    if len(rows) >= constants.COMPARISON_MIN_PAPERS:
        # _show_qa(rows, data_dir, prefix, documents)
        show_questions(rows, data_dir, prefix)
    _show_preview(documents, prefix)


# def _show_qa(rows: list[dict], data_dir: Path, prefix: str, documents: PaperDocuments) -> None:
def show_questions(rows: list[dict], data_dir: Path, prefix: str) -> None:
    """发起或恢复跨论文问答，渲染持久化的原文证据。

    参数
        rows：当前批准的论文记录。
        data_dir：本地任务及向量索引父目录。
        prefix：所属页面的会话前缀。

    返回
        None。提供跨论文问答、来源跳转和任务恢复。
    """
    tasks = ResearchTasks(data_dir)
    slot = f"{prefix}:qa:agent"
    if rows:
        st.caption("配置 DeepSeek 后，批准的问答会发送相关正文或摘要片段。")
        with st.form(f"{prefix}:qa"):
            question = st.text_input("关于这些论文的问题", max_chars=constants.QA_QUESTION_MAX_CHARS)
            if st.form_submit_button("检索并回答"):
                if question.strip():
                    # studies = [load_study(row, documents) for row in rows]
                    # result = answer_studies(studies, question.strip(), data_dir / "chroma")
                    # names = {study.corpus().paper_id: row for study, row in zip(studies, rows)}
                    # st.session_state[f"{prefix}:answer"] = (result, names)
                    attachments = [{"paper": row["paper"], "pdf_key": row.get("pdf_key")} for row in rows]
                    if start_task(tasks, slot, question.strip(), "compare", attachments,
                                  feature="f03", action="answer"):
                        st.session_state.pop(f"{prefix}:preview", None)
                        st.rerun()
    snapshot = active_snapshot(tasks, slot)
    values = snapshot.values if snapshot else {}
    show_document_approval(tasks, slot, snapshot)
    show_retry(tasks, slot, snapshot)
    show_document_status(values)
    # answer = st.session_state.get(f"{prefix}:answer")
    # if answer:
    #     result, rows_by_key = answer
    if values.get("status") == "completed" and values.get("reading"):
        result, rows_by_key = load_reading(values["reading"]), values["reading_sources"]
        st.text(values["topic"])
        if result.notice:
            st.info(result.notice)
        if not result.claims:
            st.caption("当前论文中没有找到能回答这个问题的证据。")
        for index, claim in enumerate(result.claims):
            row = rows_by_key[claim.chunk.paper_id]
            st.caption(row["paper"]["title"])
            _show_evidence(asdict(claim), row, f"{prefix}:qa", index)
        preview = st.session_state.pop(f"{prefix}:qa:preview", None)
        if preview:
            st.session_state[f"{prefix}:preview"] = preview
    show_recovery(tasks, slot, "跨论文问答", "f03", action="answer")
    if not rows:
        _show_preview(tasks.documents, prefix)
