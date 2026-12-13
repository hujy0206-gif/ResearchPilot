"""启动、审批和恢复本地 LangGraph 研究任务。

模块职责
    供用户发起和恢复跨多个步骤的研究计划，管理两级审批。
"""

from pathlib import Path

from pydantic import ValidationError
import streamlit as st

from backend.agent.nodes.workflow_planner import WorkflowPlan
from backend.core import constants
from backend.database.checkpoint import ResearchTasks
from backend.database.paper import Paper
from frontend.components.comparison import save_uploads, show_comparison_results
from frontend.components.paper_card import show_paper

_MODES = {"auto": "自动选择", "search": "检索论文", "read": "精读论文", "compare": "多论文对照"}


def _start(tasks: ResearchTasks) -> None:
    """在表单中收集研究要求和可选附件，生成可恢复的新任务。

    参数
        tasks：研究任务的持久化服务。

    返回
        None。提交时启动一个通用研究工作流。
    """
    with st.form("workflow:start"):
        topic = st.text_area("研究任务", max_chars=constants.SEARCH_TOPIC_MAX_CHARS)
        mode = st.selectbox("任务类型", list(_MODES), format_func=_MODES.__getitem__)
        files = st.file_uploader("可选 · 上传用于阅读的 PDF", type=["pdf"], accept_multiple_files=True,
                                 max_upload_size=constants.MAX_PDF_MB)
        # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
        # if st.form_submit_button("生成研究计划"):
        if st.form_submit_button("生成研究计划", type="primary"):
            if not topic.strip():
                st.error("请输入研究任务。")
                return
            try:
                attachments = save_uploads(files, tasks.documents)
            except (OSError, ValueError) as exc:
                st.error(f"上传失败。{exc}")
                return
            task_id = tasks.new_id()
            st.session_state["workflow:active"] = task_id
            with st.spinner("正在拆分研究任务…"):
                try:
                    tasks.start(task_id, topic.strip(), mode, attachments)
                except Exception:
                    st.error("建立研究计划时发生错误，请检查任务状态后重试。")


def _plan_approval(payload: dict, prefix: str) -> dict | None:
    """编辑研究目标、年份、查询和子主题，再验证审批输入。

    参数
        payload：包含计划和提示的审批内容。
        prefix：当前中断的 UI 前缀。

    返回
        用户提交的批准或取消决定，尚未提交时为 None。
    """
    plan = payload["plan"]
    if payload.get("notice"):
        st.info(payload["notice"])
    with st.form(f"{prefix}:plan"):
        objective = st.text_input("研究目标", value=plan["objective"], max_chars=constants.SEARCH_TOPIC_MAX_CHARS)
        modes = ["search", "read", "compare"]
        mode = st.selectbox("执行路径", modes, index=modes.index(plan["mode"]), format_func=_MODES.__getitem__)
        queries = st.text_area("检索词 · 每行一条", "\n".join(plan["queries"]))
        subtopics = st.text_area("子主题 · 每行一条", "\n".join(plan["subtopics"]))
        left, right = st.columns(2)
        start = left.number_input("检索起始年", constants.SEARCH_MIN_YEAR, constants.SEARCH_MAX_YEAR,
                                  value=plan["start_year"], step=1)
        end = right.number_input("检索结束年", constants.SEARCH_MIN_YEAR, constants.SEARCH_MAX_YEAR,
                                 value=plan["end_year"], step=1)
        approved = st.form_submit_button("批准计划")
        rejected = st.form_submit_button("取消任务")
    if rejected:
        return {"approved": False}
    if approved:
        try:
            updated = WorkflowPlan(mode=mode, objective=objective, queries=queries.splitlines(),
                                   subtopics=[s.strip() for s in subtopics.splitlines() if s.strip()],
                                   start_year=start, end_year=end)
        except ValidationError:
            st.error(f"请检查年份，并输入最多 {constants.SEARCH_MAX_QUERIES} 条检索词与子主题。")
            return None
        return {"approved": True, "plan": updated.model_dump(mode="json")}
    return None


def _paper_approval(payload: dict, tasks: ResearchTasks, prefix: str) -> dict | None:
    """审批入选论文及大纲，必要时把用户提供的全文绑定到对应候选。

    参数
        payload：候选论文和待确认的大纲。
        tasks：可绑定本地全文的任务服务。
        prefix：本次审批的控件前缀。

    返回
        含论文选择、大纲及可选全文绑定的决定，尚未提交时为 None。
    """
    items = {item["paper"]["paper_id"]: item for item in payload["candidates"]}
    compare = payload["mode"] == "compare"
    minimum = min(len(items), constants.COMPARISON_MIN_PAPERS if compare else 1)
    maximum = constants.WORKFLOW_MAX_SELECTED_PAPERS if compare else 1
    previous = [key for key in payload.get("previous_ids", []) if key in items]
    default = previous if len(previous) >= minimum else list(items)[:minimum]
    ids = st.multiselect("纳入论文", list(items), default=default,
                         format_func=lambda key: items[key]["paper"]["title"],
                         max_selections=maximum, key=f"{prefix}:papers")
    replacements = {}
    for key in ids:
        paper = items[key]["paper"]
        with st.expander(paper["title"]):
            st.text(paper.get("abstract") or "暂无摘要。")
            if not items[key].get("pdf_key"):
                replacements[key] = st.file_uploader(
                    "可选 · 绑定此论文的 PDF", type=["pdf"], max_upload_size=constants.MAX_PDF_MB,
                    key=f"{prefix}:pdf:{key}",
                )
    outline = st.text_area("确认或编辑研究大纲", payload["outline"],
                           max_chars=constants.WORKFLOW_MAX_OUTLINE_CHARS, key=f"{prefix}:outline")
    if st.button("取消任务", key=f"{prefix}:cancel"):
        return {"approved": False}
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # if st.button("批准论文和大纲", key=f"{prefix}:approve"):
    if st.button("批准论文和大纲", key=f"{prefix}:approve", type="primary"):
        if len(ids) < minimum or not outline.strip():
            st.error(f"请至少选择 {minimum} 篇论文并填写大纲。")
            return None
        try:
            keys = {pid: tasks.documents.save(file.getvalue(), file.name).paper_id
                    for pid, file in replacements.items() if file}
        except (OSError, ValueError) as exc:
            st.error(f"无法读取绑定的 PDF。{exc}")
            return None
        return {"approved": True, "ids": ids, "outline": outline, "pdfs": keys}
    return None


def show_workflow(data_dir: Path) -> None:
    """呈现持久化的任务状态，处理两级审批与节点重试。

    参数
        data_dir：SQLite 检查点和附件所在的目录。

    返回
        None。展示独立研究任务的新建、审批、重试和输出。
    """
    tasks = ResearchTasks(data_dir)
    _start(tasks)
    with st.form("workflow:load"):
        existing = st.text_input("恢复任务 ID")
        if st.form_submit_button("载入任务"):
            st.session_state["workflow:active"] = existing.strip()
    task_id = st.session_state.get("workflow:active")
    if not task_id:
        return
    st.code(task_id, language=None)
    try:
        snapshot = tasks.snapshot(task_id)
    except (OSError, ValueError):
        st.error("任务 ID 无效或无法读取检查点。")
        return
    if not snapshot or not snapshot.values:
        st.info("未找到此研究任务。")
        return
    values = snapshot.values
    if values.get("feature", "workflow") != "workflow":
        st.info("请在创建该任务的功能页用任务 ID 恢复。")
        return
    if snapshot.interrupts:
        pending = snapshot.interrupts[0]
        payload = pending.value
        prefix = f"workflow:{task_id}:{pending.id}"
        if payload["step"] == "plan":
            decision = _plan_approval(payload, prefix)
        else:
            st.caption(f"已执行 {values.get('round', 0)} 轮补充检索。")
            decision = _paper_approval(payload, tasks, prefix)
        if decision is not None:
            try:
                with st.spinner("正在执行已批准的任务…"):
                    tasks.resume(task_id, pending.id, decision)
            except Exception:
                st.error("工作流未完成，检查点已保存。请重新载入任务后查看或重试。")
            else:
                st.rerun()
        return
    if snapshot.next:
        if st.button("重试未完成节点", key=f"workflow:{task_id}:retry"):
            try:
                with st.spinner("正在恢复任务…"):
                    tasks.retry(task_id)
            except Exception:
                st.error("重试失败，检查点已保留。")
            else:
                st.rerun()
        return
    if values.get("status") == "cancelled":
        st.info("任务已取消。")
        return
    st.caption(f"任务完成 · 补充检索 {values.get('round', 0)} 轮")
    if values.get("outline"):
        with st.expander("已确认的研究大纲"):
            st.text(values["outline"])
    issues = [issue for result in values.get("query_results", []) for issue in result["issues"]]
    for note in dict.fromkeys([*issues, *values.get("search_notes", []), *values.get("evidence_notes", [])]):
        st.warning(note)
    if values.get("evidence"):
        show_comparison_results(values["evidence"], data_dir, f"workflow:{task_id}:results")
    else:
        for index, item in enumerate(values.get("candidates", [])):
            show_paper(Paper.model_validate(item["paper"]), f"workflow:{task_id}:result:{index}")
