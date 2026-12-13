"""上传多篇 PDF，执行 F03 对照和跨论文问答。

模块职责
    接收多篇 PDF，确认所用论文后运行可恢复的 F03 对照任务。
"""

import streamlit as st

from backend.core import constants
# [2026-12-09 · 2026-12-09-1637-integrate-p1] 原页面直调分析供核对。
# from backend.agent.graph import load_study
# from backend.tools.comparison import analyze_study, comparison_row
# from backend.tools.paper_documents import PaperDocuments
from frontend.components.agent_task import (
    active_snapshot, show_document_approval, show_document_status, show_recovery, show_retry, start_task,
)
from frontend.components.comparison import save_uploads, show_comparison_results, show_questions


# def show_comparison(data_dir: Path) -> None:
def show_comparison(tasks) -> None:
    """从选定 PDF 发起可审批、可恢复的 F03 对照任务。

    参数
        tasks：通用 SQLite 任务与 PDF 附件服务。

    返回
        None。创建、显示或恢复 F03 对照任务。
    """
    # documents = PaperDocuments(data_dir / "uploads")
    prefix = "compare:agent"
    files = st.file_uploader(
        f"上传 {constants.COMPARISON_MIN_PAPERS}–{constants.COMPARISON_MAX_PAPERS} 篇论文 PDF",
        type=["pdf"], accept_multiple_files=True, max_upload_size=constants.MAX_PDF_MB,
        key="compare:files",
    )
    st.caption("论文和索引保留在本机。配置 DeepSeek 时会发送相关证据片段。")
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # if st.button("生成对照表", key="compare:run"):
    if st.button("生成对照表", key="compare:run", type="primary"):
        # for key in ("compare:rows", "compare:answer", "compare:preview"):
        for key in ("compare:qa:agent:id", "compare:preview"):
            st.session_state.pop(key, None)
        try:
            if len(files) < constants.COMPARISON_MIN_PAPERS:
                raise ValueError(f"请至少选择 {constants.COMPARISON_MIN_PAPERS} 篇 PDF。")
            # with st.spinner("正在解析和分析论文…"):
            with st.spinner("正在为审批准备论文…"):
                # items = save_uploads(files, documents)
                items = save_uploads(files, tasks.documents)
                if len(items) < constants.COMPARISON_MIN_PAPERS:
                    raise ValueError("去除重复 PDF 后，论文数量不足。")
                # studies = [load_study(item, documents) for item in items]
                # st.session_state["compare:rows"] = [comparison_row(s, analyze_study(s)) for s in studies]
                if start_task(tasks, prefix, "按研究问题、方法、数据集和结果对照选定论文", "compare", items, feature="f03"):
                    st.rerun()
        except (OSError, ValueError) as exc:
            st.error(f"无法生成对照表。{exc}")
    snapshot = active_snapshot(tasks, prefix)
    values = snapshot.values if snapshot else {}
    show_document_approval(tasks, prefix, snapshot)
    show_retry(tasks, prefix, snapshot)
    show_document_status(values)
    # rows = st.session_state.get("compare:rows")
    rows = values.get("evidence") if values.get("status") == "completed" else []
    if rows:
        # show_comparison_results(rows, data_dir, "compare")
        show_comparison_results(rows, tasks.database.parent, "compare")
    else:
        show_questions([], tasks.database.parent, "compare")
    show_recovery(tasks, prefix, "多论文对照", "f03", action="analyze")
