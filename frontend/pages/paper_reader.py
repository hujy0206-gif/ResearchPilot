"""PDF 上传、结构浏览、论文分析和带原页定位的问答。

模块职责
    浏览单篇 PDF 的文档结构，发起有证据的分析和问答任务。
"""

from hashlib import sha256

import streamlit as st

from backend.agent.nodes.document_task import load_reading
from backend.core import constants

from backend.ingestion.pdf_parser import MAX_PDF_MB, PDFReadError, render_pdf_page
from backend.tools.paper_documents import describe_upload
# [2026-12-09 · 2026-12-09-1637-integrate-p1] 分析与问答改由共享图调度。
# from backend.tools.pdf_tools import ANALYSIS_FIELDS, analyze_paper, answer_paper, parse_paper
from backend.tools.pdf_tools import ANALYSIS_FIELDS, parse_paper
from frontend.components.agent_task import (
    active_snapshot, show_document_approval, show_document_status, show_recovery, show_retry, start_task,
)

_TASK_PREFIX = "f02:agent"


def _open_page(page: int):
    """点击引文后更新物理页预览，回调在组件重新渲染前执行。

    参数
        page：从 1 起算的 PDF 物理页。

    返回
        None。更新会话里的原文预览状态。
    """
    st.session_state["reader:page"] = page
    st.session_state["reader:preview"] = True


def _show_claims(result, keys, prefix):
    """展示结论和证据原文，页码由解析器生成。

    参数
        result：已校验的阅读结果。
        keys：要渲染的类别及展示名。
        prefix：证据控件命名空间。

    返回
        None。显示原文证据和定位按钮。
    """
    if result.notice:
        st.info(result.notice)
    for key, label in keys:
        if label:
            st.markdown(f"#### {label}")
        claims = [claim for claim in result.claims if claim.category == key]
        if not claims:
            st.caption("当前论文中没有找到足够的证据。")
        for index, claim in enumerate(claims):
            if claim.statement:
                st.text(claim.statement)
            st.text(claim.quote)
            st.button(f"查看 PDF 第 {claim.chunk.page_start} 页 · {claim.chunk.section}",
                      key=f"{prefix}:{key}:{index}", on_click=_open_page,
                      args=(claim.chunk.page_start,))


def _clear_reader():
    """更换或移除上传文件时清除解析结果、提问和旧页码。

    参数
        无显式参数。

    返回
        None。清理当前 PDF 相关控件与结果状态。
    """
    for key in list(st.session_state):
        if key.startswith("reader:") and key != "reader:upload":
            del st.session_state[key]


def _show_structure(paper):
    """按章节聚合正文，表格和参考文献也可在此查看。

    参数
        paper：已解析出的论文结构。

    返回
        None。渲染摘要、按章正文和表格。
    """
    st.subheader("摘要")
    st.text(paper.abstract or "未识别到独立摘要。")
    sections = {}
    for chunk in paper.chunks:
        if chunk.chunk_type == "text":
            sections.setdefault(chunk.section, []).append(chunk)
    with st.expander(f"章节正文（{len(sections)}）"):
        if sections:
            selected = st.selectbox("章节", list(sections), key="reader:section")
            for chunk in sections[selected]:
                st.caption(f"PDF 第 {chunk.page_start} 页")
                st.text(chunk.content)
        else:
            st.caption("当前 PDF 没有可展示的正文。")
    with st.expander(f"识别到的表格（{len(paper.tables)}）"):
        if paper.tables:
            index = st.selectbox("表格", range(len(paper.tables)), key="reader:table",
                                 format_func=lambda i: f"表 {i + 1} · PDF 第 {paper.tables[i].page} 页")
            table = paper.tables[index]
            st.caption(table.section)
            st.table([list(row) for row in table.rows])
            st.button(f"查看表格原页 · PDF 第 {table.page} 页", on_click=_open_page, args=(table.page,))
        else:
            st.caption("未识别到表格，可通过原页预览查看排版。")


def _switch_upload():
    """更换上传文件时解除当前页与旧任务的关联。

    参数
        无显式参数。

    返回
        None。清空当前页面与旧任务 ID 的关联。
    """
    st.session_state.pop(f"{_TASK_PREFIX}:id", None)


def _launch(tasks, data, paper, topic, action):
    """用户发起任务时保存附件，供审批和跨会话恢复使用。

    参数
        tasks：检查点和附件服务。
        data：当前 PDF 字节。
        paper：已解析的本篇论文。
        topic：分析目标或原问题。
        action：分析或问答动作。

    返回
        None。保存证据文件，发起任务并显示计划。
    """
    try:
        item = describe_upload(tasks.documents.save(data, paper.title))
    except (OSError, PDFReadError) as exc:
        st.error(f"无法保存任务附件。{exc}")
        return
    if start_task(tasks, _TASK_PREFIX, topic, "read", [item], feature="f02", action=action):
        st.rerun()


# def show_paper_reader():
def show_paper_reader(tasks):
    """保留 PDF 结构浏览，分析和问答走可审批的 F02 路径。

    参数
        tasks：SQLite 恢复和 PDF 附件服务。

    返回
        None。展示上传、结构、原页、问答与任务进度。
    """
    uploaded = st.file_uploader("上传论文 PDF", type=["pdf"], key="reader:upload", max_upload_size=MAX_PDF_MB,
                                help=f"单个文件不超过 {MAX_PDF_MB} MB。", on_change=_switch_upload)
    snapshot = active_snapshot(tasks, _TASK_PREFIX)
    values = snapshot.values if snapshot else {}
    attachments = values.get("attachments", [])
    # if uploaded is None:
    if uploaded is None and not attachments:
        _clear_reader()
        show_recovery(tasks, _TASK_PREFIX, "单篇阅读", "f02")
        return
    # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
    # if uploaded.size > MAX_PDF_MB * 1024**2:
    # if uploaded.size > MAX_PDF_MB * constants.BYTES_PER_MIB:
    if uploaded and uploaded.size > MAX_PDF_MB * constants.BYTES_PER_MIB and not attachments:
        _clear_reader()
        st.error(f"请选择 {MAX_PDF_MB} MB 以内的 PDF。")
        show_recovery(tasks, _TASK_PREFIX, "单篇阅读", "f02")
        return
    # data = uploaded.getvalue()
    if attachments:
        item = attachments[0]
        try:
            data = tasks.documents.read(item["pdf_key"])
        except (OSError, PDFReadError):
            st.error("无法读取任务保存的 PDF 附件。")
            show_recovery(tasks, _TASK_PREFIX, "单篇阅读", "f02")
            return
        filename = item["paper"]["title"]
    else:
        data, filename = uploaded.getvalue(), uploaded.name
    fingerprint = sha256(data).digest()
    if st.session_state.get("reader:fingerprint") != fingerprint:
        _clear_reader()
        st.session_state["reader:fingerprint"] = fingerprint
        try:
            with st.spinner("正在解析 PDF…"):
                # st.session_state["reader:paper"] = parse_paper(data, uploaded.name)
                st.session_state["reader:paper"] = parse_paper(data, filename)
        except PDFReadError as exc:
            st.session_state["reader:error"] = str(exc)
    if "reader:error" in st.session_state:
        st.error(st.session_state["reader:error"])
        show_recovery(tasks, _TASK_PREFIX, "单篇阅读", "f02")
        return
    paper = st.session_state["reader:paper"]
    st.header(paper.title)
    st.caption(f"{paper.page_count} 个 PDF 物理页 · 引用从 PDF 首页算第 1 页")
    for warning in paper.warnings:
        st.warning(warning)
    _show_structure(paper)
    show_document_approval(tasks, _TASK_PREFIX, snapshot)
    show_retry(tasks, _TASK_PREFIX, snapshot)
    show_document_status(values)
    if values.get("status") == "completed" and values.get("reading"):
        result = load_reading(values["reading"])
        if values["action"] == "analyze":
            st.session_state["reader:analysis"] = result
        else:
            st.session_state["reader:answer"] = (values["topic"], result)
    if paper.chunks:
        # st.caption("配置 DeepSeek 后，执行分析或提问时会发送相关文字片段以生成回答。")
        st.caption("创建分析或问答任务时会在本机保存此 PDF。配置 DeepSeek 时，批准后会发送相关片段。")
        # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
        # if st.button("分析论文", key="reader:analyze"):
        if st.button("分析论文", key="reader:analyze", type="primary"):
            # with st.spinner("正在整理研究问题、方法、实验和结论…"):
            #     st.session_state["reader:analysis"] = analyze_paper(paper)
            _launch(tasks, data, paper, "分析研究问题、方法、实验和结论", "analyze")
        if "reader:analysis" in st.session_state:
            _show_claims(st.session_state["reader:analysis"],
                         [(key, spec[0]) for key, spec in ANALYSIS_FIELDS.items()], "reader:analysis")
        with st.form("reader:qa", clear_on_submit=False):
            # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
            # question = st.text_input("关于本篇论文的问题", max_chars=1000, key="reader:question")
            question = st.text_input("关于本篇论文的问题", max_chars=constants.QA_QUESTION_MAX_CHARS, key="reader:question")
            # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
            # if st.form_submit_button("查找答案"):
            if st.form_submit_button("查找答案", type="primary"):
                # with st.spinner("正在检索并核对证据…"):
                #     st.session_state["reader:answer"] = (question, answer_paper(paper, question))
                if question.strip():
                    _launch(tasks, data, paper, question.strip(), "answer")
                else:
                    st.error("请输入问题。")
        if "reader:answer" in st.session_state:
            asked, result = st.session_state["reader:answer"]
            st.text(asked)
            _show_claims(result, [("answer", None)], "reader:answer")
    if st.checkbox("显示 PDF 原页", key="reader:preview"):
        number = (st.number_input("PDF 物理页码", 1, paper.page_count, 1, key="reader:page")
                  if paper.page_count > 1 else 1)
        try:
            st.image(render_pdf_page(data, number), caption=f"PDF 第 {number} 页")
        except (PDFReadError, RuntimeError):
            st.error("无法渲染此页。")
    show_recovery(tasks, _TASK_PREFIX, "单篇阅读", "f02")
