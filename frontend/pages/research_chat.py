"""研究对话页。项目限定材料与历史，所有工具执行仍由原 LangGraph 审批。"""

import sqlite3

import streamlit as st

from backend.core import constants as C
from backend.core.config import load_config
from backend.database.chat_memory import ChatMemory
from backend.database.checkpoint import ResearchTasks
from backend.database.project_library import ProjectLibrary
from backend.tools.comparison import DIMENSIONS
from frontend.components.agent_task import resume_task, show_document_approval, show_retry
from frontend.components.comparison import save_uploads
from frontend.components.workspace_ui import show_banner
from frontend.pages.workflow import _paper_approval, _plan_approval

ROUTES = {
    "研究工作流": ("workflow", "auto", "analyze"),
    "检索论文": ("workflow", "search", "analyze"),
    "单篇精读": ("f02", "read", "analyze"),
    "单篇追问": ("f02", "read", "answer"),
    "多篇对比": ("f03", "compare", "analyze"),
    "跨论文追问": ("f03", "compare", "answer"),
}


def result_text(values):
    """把终态整理为用户可回看的文字、简短上下文和本项目的材料引用。"""
    if values.get("status") == "cancelled":
        return "任务已取消。", "", []
    lines = []
    findings = []
    items = [*values.get("candidates", []), *values.get("attachments", []), *values.get("selected", [])]
    if values.get("demo"):
        lines.append("离线演示 · 以下为合成结果。")
    if values.get("outline"):
        lines.append("已确认的大纲：" + values["outline"])

    def evidence(claim, title):
        """保留论文、页码或章节和原句，摘要材料不会伪装成全文引用。"""
        chunk = claim["chunk"]
        page = f"PDF 第 {chunk['page_start']} 页" if chunk["page_start"] else "摘要"
        location = f"{title} · {page} · {chunk['section']}"
        statement = claim["statement"] or claim["quote"]
        findings.append(statement)
        lines.append(f"{statement}\n〔{location}〕“{claim['quote']}”")

    reading = values.get("reading", {})
    for claim in reading.get("claims", []):
        item = values.get("reading_sources", {}).get(claim["chunk"]["paper_id"], {})
        evidence(claim, item.get("paper", {}).get("title", "所选论文"))
    if reading.get("notice"):
        lines.append(reading["notice"])
    for row in values.get("evidence", []):
        lines.append(row["paper"]["title"])
        for dimension, claims in row["claims"].items():
            lines.append(DIMENSIONS[dimension][0] + ("：" if claims else "：证据不足"))
            for claim in claims:
                evidence(claim, row["paper"]["title"])
    if not reading and not values.get("evidence"):
        for item in values.get("candidates", []):
            paper = item["paper"]
            findings.append(paper["title"])
            lines.append(" · ".join(str(x) for x in (paper["title"], paper.get("year"), paper.get("paper_url")) if x))
    if not findings:
        lines.append("没有取得可核对的结果。")
    for report in values.get("query_results", []):
        lines.extend(report.get("issues", []))
    lines.extend(values.get("search_notes", []))
    lines.extend(values.get("evidence_notes", []))
    return "\n\n".join(dict.fromkeys(lines)), "；".join(findings)[:C.CHAT_CONTEXT_ITEM_CHARS], items


def _pending(memory, project, turn, tasks):
    """从该项目保存的 ID 恢复审批或封存结果，刷新时不重新执行工具。"""
    task = turn["task"]
    prefix = f"chat:{task}"
    st.session_state[prefix + ":id"] = task
    snapshot = tasks.snapshot(task)
    if not snapshot or not snapshot.values:
        st.warning("这条消息尚无任务检查点。如果启动已中断，可以结束本轮再发送。")
        if st.button("结束未启动的任务", key=prefix):
            memory.finish(project, task, "任务未启动。", "")
            st.rerun()
    elif snapshot.interrupts:
        pending = snapshot.interrupts[0]
        data = pending.value
        if data["step"] == "document_plan":
            show_document_approval(tasks, prefix, snapshot)
        else:
            key = f"{prefix}:{pending.id}"
            decision = (_plan_approval(data, key) if data["step"] == "plan"
                        else _paper_approval(data, tasks, key))
            if decision is not None:
                resume_task(tasks, prefix, pending, decision)
    elif snapshot.next:
        show_retry(tasks, prefix, snapshot)
    else:
        memory.finish(project, task, *result_text(snapshot.values))
        st.rerun()


def show_chat():
    """选择或建立研究项目，显示对话、材料与偏好，并将新请求交给已有任务服务。"""
    path = load_config()
    library, tasks = ProjectLibrary(path), ResearchTasks(path.parent)
    memory = ChatMemory(path)
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # st.title("研究对话")
    # 先生成内容占位。选好项目后把名称写到页首，切换时不用一路滚回侧栏核对。
    banner = st.container()
    with st.sidebar:
        with st.form("chat:create"):
            name = st.text_input("新项目名称", max_chars=C.PROJECT_NAME_MAX_CHARS)
            # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
            # if st.form_submit_button("创建或打开项目"):
            if st.form_submit_button("创建或打开项目", type="primary"):
                try:
                    st.session_state["chat:project"] = library.create_project(name)
                except ValueError as exc:
                    st.error(str(exc))
        project = st.selectbox("当前研究项目", library.projects(), key="chat:project")
        with st.expander("跨项目研究偏好"):
            with st.form("chat:preferences"):
                value = st.text_area("本机共用的偏好（清空后保存可移除）", memory.preference(),
                                     max_chars=C.CHAT_PREFERENCE_MAX_CHARS)
                if st.form_submit_button("保存偏好"):
                    memory.preference(value)
                    st.success("已保存。")
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # if not project:
    #     st.info("请先在侧栏创建研究项目。已有收藏项目也可以直接打开。")
    #     return
    # st.caption(f"当前项目 · {project}")
    # turns = memory.history(project)
    with banner:
        show_banner("研究对话", "检索、阅读和对比论文，并在同一项目里继续追问。",
                    eyebrow=f"当前项目 · {project}" if project else "ResearchPilot")
    if not project:
        with st.container(border=True, key="rp-chat-empty"):
            st.subheader("先选一个研究项目")
            st.write("在侧栏打开已有项目，或输入名称创建项目。每个项目会保存自己的对话与论文材料。")
        return
    turns = memory.history(project)
    if not turns:
        with st.container(border=True, key="rp-chat-empty"):
            st.subheader("开始你的第一轮研究")
            st.write("选择本轮操作，也可以上传 PDF。从一个具体的问题开始，例如「这篇论文用了哪些实验指标？」。")
    for turn in turns:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            if turn["reply"] is None:
                _pending(memory, project, turn, tasks)
                return
            st.text(turn["reply"])
    # 项目和上一回合共同限定输入控件，避免跨项目继承附件或重复提交上传。
    key = f"chat:compose:{project}:{turns[-1]['id'] if turns else 0}"
    materials = {paper.paper_id: {"paper": paper.model_dump(mode="json")} for paper in library.papers(project)}
    materials.update(memory.materials(project))
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # route = st.selectbox("本轮操作", list(ROUTES), key=key + ":route")
    tray = st.container(border=True, key="rp-chat-tools")
    tray.subheader("本轮设置")
    options, attachments = tray.columns([1, 1.35])
    route = options.selectbox("本轮操作", list(ROUTES), key=key + ":route")
    feature, mode, action = ROUTES[route]
    # 延续上一轮已经批准的材料；搜索候选仍由用户挑选，以免把整个结果集作为阅读范围。
    previous_ids = []
    if turns and feature in {"f02", "f03"}:
        previous = tasks.snapshot(turns[-1]["task"])
        state = previous.values if previous else {}
        if state.get("status") == "completed":
            previous_ids = [item["paper"]["paper_id"] for item in
                            (state.get("selected") or state.get("attachments", []))
                            if item["paper"]["paper_id"] in materials]
        if feature == "f02" and len(previous_ids) != 1:
            previous_ids = []
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # selected = st.multiselect("使用项目中的论文", list(materials), default=previous_ids,
    #                           format_func=lambda pid: materials[pid]["paper"]["title"], key=key + ":papers:" + feature)
    # files = st.file_uploader("或上传本轮 PDF", type=["pdf"], accept_multiple_files=True,
    #                          max_upload_size=C.MAX_PDF_MB, key=key + ":files")
    # follow = st.checkbox("结合本项目最近对话", value=True, key=key + ":follow")
    # demo = route == "检索论文" and st.checkbox("使用离线演示数据", key=key + ":demo")
    selected = attachments.multiselect(
        "使用项目中的论文", list(materials), default=previous_ids,
        format_func=lambda pid: materials[pid]["paper"]["title"], key=key + ":papers:" + feature,
        placeholder="选择本轮使用的论文" if materials else "当前项目还没有论文",
    )
    files = attachments.file_uploader("或上传本轮 PDF", type=["pdf"], accept_multiple_files=True,
                                      max_upload_size=C.MAX_PDF_MB, key=key + ":files")
    follow = options.checkbox("结合本项目最近对话", value=True, key=key + ":follow")
    demo = route == "检索论文" and options.checkbox("使用离线演示数据", key=key + ":demo")
    question = st.chat_input("输入研究目标或对论文的追问", max_chars=C.SEARCH_TOPIC_MAX_CHARS, key=key)
    if question and question.strip():
        try:
            items = {pid: materials[pid] for pid in selected}
            for item in save_uploads(files, tasks.documents):
                items[item["paper"]["paper_id"]] = item
            if feature == "f02" and len(items) != 1:
                raise ValueError("请为单篇任务选择或上传一篇论文。")
            if feature == "f03" and not C.COMPARISON_MIN_PAPERS <= len(items) <= C.COMPARISON_MAX_PAPERS:
                raise ValueError(f"请选择或上传 {C.COMPARISON_MIN_PAPERS} 至 {C.COMPARISON_MAX_PAPERS} 篇不同论文。")
            topic = memory.topic(project, question, follow)
            task = tasks.new_id()
            memory.begin(project, task, question.strip())
        except (ValueError, OSError, sqlite3.IntegrityError) as exc:
            st.error(f"无法提交本轮任务。{exc}")
            return
        try:
            tasks.start(task, topic, mode, list(items.values()), feature=feature, action=action, demo=demo)
        except Exception:
            st.warning("启动未完成，请刷新后查看检查点。")
            return
        st.rerun()


