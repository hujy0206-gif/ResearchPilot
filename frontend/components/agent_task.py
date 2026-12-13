"""供 F01、F02、F03 复用的任务审批、重试和恢复组件。

模块职责
    封装已持久化任务的启动、审批、取消、重试和恢复控件。
"""

import streamlit as st

from backend.agent.nodes.document_task import FEATURE_ACTION_LABELS
from backend.database.checkpoint import ResearchTasks


def start_task(tasks: ResearchTasks, prefix: str, topic: str, mode: str, items: list[dict], **options) -> bool:
    """先记录任务 ID，再启动图，故障时仍可用此 ID 读取检查点。

    参数
        tasks：SQLite 任务服务。
        prefix：页面会话键命名空间。
        topic：任务内容。
        mode：任务路线。
        items：论文附件。
        options：补充的功能、动作等配置。

    返回
        任务进入检查点或审批流程时为 True，失败显示错误并返回 False。
    """
    task_id = tasks.new_id()
    st.session_state[f"{prefix}:id"] = task_id
    try:
        tasks.start(task_id, topic, mode, items, **options)
    except (OSError, ValueError) as exc:
        st.error(f"无法建立任务。{exc}")
    except Exception:
        st.error("任务启动失败，可通过任务 ID 查看或重试。")
    else:
        return True
    return False


def active_snapshot(tasks: ResearchTasks, prefix: str):
    """读取当前功能页选择的任务快照。

    参数
        tasks：SQLite 任务服务。
        prefix：当前功能会话命名空间。

    返回
        当前会话选择的任务快照，没有任务或读取失败时为 None。
    """
    task_id = st.session_state.get(f"{prefix}:id")
    if task_id:
        try:
            return tasks.snapshot(task_id)
        except (OSError, ValueError):
            st.error("无法读取任务检查点。")
    return None


def show_recovery(tasks: ResearchTasks, prefix: str, label: str, feature: str, *, action=None):
    """载入同类任务，拒绝把其他功能的快照交给当前页面。

    参数
        tasks：SQLite 任务服务。
        prefix：当前任务会话键前缀。
        label：界面功能名称。
        feature：允许载入的入口。
        action：可选的任务动作限制。

    返回
        None。有效提交更新会话选中任务并触发重绘。
    """
    task_id = st.session_state.get(f"{prefix}:id")
    if task_id:
        st.caption(f"{label}任务 ID")
        st.code(task_id, language=None)
    with st.form(f"{prefix}:restore"):
        entered = st.text_input(f"恢复{label}任务 ID")
        if st.form_submit_button("载入"):
            try:
                snapshot = tasks.snapshot(entered)
            except (OSError, ValueError):
                st.error("任务 ID 无效或无法读取。")
                return
            values = snapshot.values if snapshot else {}
            # 只有入口和请求的动作匹配时才载入快照，避免在分析界面继续另一项问答任务。
            if values.get("feature") != feature or (action and values.get("action") != action):
                st.error(f"此 ID 没有对应的{label}任务。")
                return
            st.session_state[f"{prefix}:id"] = entered.strip()
            st.rerun()


def resume_task(tasks: ResearchTasks, prefix: str, pending, decision: dict):
    """提交当前中断的决定，刷新后才渲染新的任务快照。

    参数
        tasks：SQLite 任务服务。
        prefix：保存任务 ID 的会话前缀。
        pending：当前中断对象。
        decision：用户审批结果。

    返回
        None。提交决定，成功时触发重绘。
    """
    try:
        tasks.resume(st.session_state[f"{prefix}:id"], pending.id, decision)
    except Exception:
        st.error("任务未执行完毕。检查点已保存，可刷新状态后重试。")
    else:
        st.rerun()


def show_retry(tasks: ResearchTasks, prefix: str, snapshot):
    """只在存在待执行节点且无需审批时提供重试。

    参数
        tasks：SQLite 任务服务。
        prefix：当前任务的会话前缀。
        snapshot：最新任务快照。

    返回
        None。仅为可恢复的待执行节点提供重试。
    """
    # 等待审批的任务由审批按钮继续；执行中断且仍有待运行节点时才显示重试。
    if snapshot and snapshot.next and not snapshot.interrupts:
        if st.button("重试未完成节点", key=f"{prefix}:retry"):
            try:
                tasks.retry(st.session_state[f"{prefix}:id"])
            except Exception:
                st.error("重试失败，检查点已保留。")
            else:
                st.rerun()


def show_document_approval(tasks: ResearchTasks, prefix: str, snapshot):
    """展示本次批准范围，确认后才执行文档工具。

    参数
        tasks：SQLite 任务服务。
        prefix：当前功能的会话键前缀。
        snapshot：包含等待审批数据的最新快照。

    返回
        None。显示材料、计划与批准或取消操作。
    """
    if not snapshot or not snapshot.interrupts:
        return
    pending = snapshot.interrupts[0]
    payload = pending.value
    plan = payload["plan"]
    operation = FEATURE_ACTION_LABELS[plan["operation"]]
    st.caption("待批准 · " + operation)
    st.text(payload["topic"])
    st.text("纳入论文 · " + "、".join(payload["titles"]))
    st.caption(" · ".join(plan["steps"]))
    left, right = st.columns(2)
    if left.button("批准" + operation, key=f"{prefix}:approve:{pending.id}"):
        with st.spinner("正在读取和核验证据…"):
            resume_task(tasks, prefix, pending, {"approved": True})
    if right.button("取消", key=f"{prefix}:cancel:{pending.id}"):
        resume_task(tasks, prefix, pending, {"approved": False})


def show_document_status(values: dict):
    """报告本次有界补证和仍未覆盖的字段。

    参数
        values：文档任务快照中的状态值。

    返回
        None。在界面报告取消状态和补检索缺口。
    """
    if values.get("status") == "cancelled":
        st.info("任务已取消。")
    if values.get("status") == "completed" and values.get("document_round"):
        st.caption(f"已在选定论文内补充检索 {values['document_round']} 轮。")
        if values.get("document_needs_evidence"):
            st.caption("有些问题或维度仍缺少可核对的证据。")
