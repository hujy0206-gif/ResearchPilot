"""独立智能对话。以聊天输入为入口，复用研究工具、审批和 SQLite 历史。"""

import sqlite3
from uuid import uuid4

import streamlit as st

from backend.agent.smart_chat import choose_route, general_reply
from backend.core import constants as C
from backend.core.config import load_config
from backend.database.chat_memory import ChatMemory
from backend.database.checkpoint import ResearchTasks
from frontend.components.comparison import save_uploads
from frontend.pages.research_chat import _pending

# 使用独立的数据目录和历史键，普通聊天不会加入研究项目的历史或材料。
_CONVERSATION = "conversation"
_MODES = {"自动": "auto", "论文检索": "search", "论文对照": "compare", "PDF 问答": "qa"}


def _submit(text, files, selected, mode, memory, tasks, history):
    """校验附件并选择工具。研究工具保留人审，普通问题直接生成。"""
    try:
        if not text.strip() and mode == "search":
            raise ValueError("请先输入要检索的论文主题。")
        question = text.strip() or "总结选定论文的研究问题、方法和主要结论。"
        labels = [item["paper"]["title"] for item in selected] + [file.name for file in files]
        with st.spinner("正在理解你的请求…"):
            route = choose_route(question, labels, history) if mode == "auto" else mode
        # 检索只接收主题。上传文件时提示可用的模式，避免论文被静默丢弃。
        if route == "search" and files:
            raise ValueError("论文检索使用文字主题。若要阅读附件，请选择 PDF 问答或论文对照。")
        uploads = save_uploads(files, tasks.documents)
        items = {item["paper"]["paper_id"]: item for item in [*selected, *uploads]}
        if route == "qa" and not items:
            raise ValueError("PDF 问答需要上传或选择至少一份 PDF。")
        if route == "compare" and len(items) < C.COMPARISON_MIN_PAPERS:
            raise ValueError(f"论文对照需要至少 {C.COMPARISON_MIN_PAPERS} 份不同的 PDF。")
        if len(items) > C.COMPARISON_MAX_PAPERS:
            raise ValueError(f"单轮最多使用 {C.COMPARISON_MAX_PAPERS} 份论文。")
        topic = memory.topic(_CONVERSATION, question, True) if route != "general" else ""
        task_id = uuid4().hex
        memory.begin(_CONVERSATION, task_id, question)
    except (OSError, ValueError, sqlite3.Error) as exc:
        st.error(f"无法发送。{exc}")
        return
    if route == "general":
        with st.spinner("正在生成回答…"):
            reply, summary = general_reply(question, history)
        memory.finish(_CONVERSATION, task_id, reply, summary, items.values())
    else:
        if route == "search":
            feature, graph_mode, action, attachments = "f01", "search", "analyze", []
        else:
            single = len(items) == 1
            feature, graph_mode = ("f02", "read") if single else ("f03", "compare")
            action = "analyze" if route == "compare" or not text.strip() else "answer"
            attachments = list(items.values())
        try:
            tasks.start(task_id, topic, graph_mode, attachments, feature=feature, action=action)
        except Exception:
            st.warning("任务启动中断。可以刷新页面恢复或结束本轮。")
            return
    st.rerun()


def show_smart_chat():
    """呈现最近对话和底部输入栏。重新打开本页可读取历史或恢复审批。"""
    data_dir = load_config().parent / "smart_chat"
    data_dir.mkdir(parents=True, exist_ok=True)
    memory = ChatMemory(data_dir / "history.sqlite3")
    tasks = ResearchTasks(data_dir)
    history = memory.history(_CONVERSATION)

    st.title("智能对话")
    if not history:
        st.write("直接提问，也可以找论文、上传 PDF 提问或比较论文。")
        st.caption("例如「找几篇关于小样本文档检索的论文」")
    with st.sidebar:
        show_all = st.checkbox("显示更早的对话", key="smart:all",
                               disabled=len(history) <= C.SMART_CHAT_VISIBLE_TURNS)
    for turn in history if show_all else history[-C.SMART_CHAT_VISIBLE_TURNS:]:
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            if turn["reply"] is None:
                _pending(memory, _CONVERSATION, turn, tasks)
                return
            st.markdown(turn["reply"])

    with st.container(border=True, key="rp-chat-tools"):
        mode_col, materials_col = st.columns([1, 2])
        mode = mode_col.selectbox("对话模式", list(_MODES), key="smart:mode")
        materials = {pid: item for pid, item in memory.materials(_CONVERSATION).items() if item.get("pdf_key")}
        selected = materials_col.multiselect(
            "复用已读 PDF", list(materials), format_func=lambda pid: materials[pid]["paper"]["title"],
            placeholder="选择先前用过的 PDF，或从输入框上传", key="smart:materials",
        )
    message = st.chat_input("输入问题，或点击加号上传 PDF", key="smart:input",
                            accept_file="multiple", file_type=["pdf"],
                            max_upload_size=C.MAX_PDF_MB, max_chars=C.SEARCH_TOPIC_MAX_CHARS)
    if message and (message.text.strip() or message.files):
        _submit(message.text, message.files, [materials[pid] for pid in selected],
                _MODES[mode], memory, tasks, history)
