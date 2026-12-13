"""论文检索表单、结果筛选及收藏入口。

模块职责
    收集研究主题和筛选条件，提交检索审批并可收藏结果。
"""

import streamlit as st
from pydantic import ValidationError

from backend.core import constants

# [2026-12-09 · 2026-12-09-1637-integrate-p1] 原页面直接调用，供迁移核对。
# from backend.agent.nodes.planner import plan_search
# from backend.agent.nodes.search import demo_search, search_papers
from backend.agent.nodes.workflow_planner import WorkflowPlan
from backend.database.paper import Paper
from frontend.components.agent_task import active_snapshot, resume_task, show_recovery, show_retry, start_task
from frontend.components.paper_card import show_paper


# def show_research(library):
def show_research(library, tasks):
    """原检索入口使用可审批和恢复的 F01 Agent。

    参数
        library：本地论文收藏库。
        tasks：统一的 Agent 检查点任务服务。

    返回
        None。管理 F01 的计划审批、搜索任务及界面结果。
    """
    prefix = "search:agent"
    snapshot = active_snapshot(tasks, prefix)
    values = snapshot.values if snapshot else {}
    with st.form("topic_form"):
        # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
        # topic = st.text_input("研究问题或主题", max_chars=1000,
        topic = st.text_input("研究问题或主题", max_chars=constants.SEARCH_TOPIC_MAX_CHARS,
                              placeholder="检索近三年关于多模态大语言模型的论文")
        demo = st.checkbox("离线演示（虚构论文）")
        # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
        # if st.form_submit_button("生成检索计划"):
        if st.form_submit_button("生成检索计划", type="primary"):
            if not topic.strip() and not demo:
                st.error("请输入研究问题或主题。")
            else:
                with st.spinner("正在生成检索计划…"):
                    # plan, notice = ((SearchPlan(queries=["multimodal research papers"]), None)
                    #                 if demo else plan_search(topic.strip()))
                    # st.session_state["plan"] = plan
                    # st.session_state["notice"] = notice
                    # st.session_state["demo"] = demo
                    # st.session_state["plan_revision"] = st.session_state.get("plan_revision", 0) + 1
                    # st.session_state.pop("result", None)
                    started = start_task(tasks, prefix, topic.strip() or "多模态论文演示", "search", [],
                                         feature="f01", demo=demo)
                if started:
                    st.rerun()

    if snapshot and snapshot.interrupts:
        pending = snapshot.interrupts[0]
        plan = WorkflowPlan.model_validate(values["plan"])
        revision = pending.id
        if values.get("planner_notice"):
            st.info(values["planner_notice"])
        if values.get("demo"):
            st.info("离线演示使用固定的虚构论文，支持按年份筛选。")
        # 新计划使用独立的 widget key，避免重用上一轮编辑过的检索条件。
        with st.form("search_form"):
            # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
            # queries = st.text_area("检索词（每行一个，最多四个）", "\n".join(plan.queries),
            queries = st.text_area(f"检索词（每行一个，最多 {constants.SEARCH_MAX_QUERIES} 个）", "\n".join(plan.queries),
                                   key=f"queries_{revision}")
            subtopics = st.text_area("补检索子主题（每行一个）", "\n".join(plan.subtopics),
                                     key=f"subtopics_{revision}")
            left, right = st.columns(2)
            # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
            # start = left.number_input("起始年份", min_value=1600, max_value=2100,
            start = left.number_input("起始年份", min_value=constants.SEARCH_MIN_YEAR,
                                      max_value=constants.SEARCH_MAX_YEAR,
                                      value=plan.start_year, step=1, key=f"start_{revision}")
            # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
            # end = right.number_input("结束年份", min_value=1600, max_value=2100,
            end = right.number_input("结束年份", min_value=constants.SEARCH_MIN_YEAR,
                                      max_value=constants.SEARCH_MAX_YEAR,
                                     value=plan.end_year, step=1, key=f"end_{revision}")
            # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
            # if st.form_submit_button("检索论文"):
            if st.form_submit_button("检索论文", type="primary"):
                # st.session_state.pop("result", None)
                try:
                    # active = SearchPlan(queries=queries.splitlines(), start_year=start, end_year=end)
                    active = WorkflowPlan(mode="search", objective=plan.objective, queries=queries.splitlines(),
                                          subtopics=[item.strip() for item in subtopics.splitlines() if item.strip()],
                                          start_year=start, end_year=end)
                except ValidationError:
                    # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
                    # st.error("请输入 1–4 个检索词，并检查年份的先后顺序。")
                    # st.error(f"请输入 {constants.SEARCH_MIN_QUERIES}–{constants.SEARCH_MAX_QUERIES} 个检索词，并检查年份的先后顺序。")
                    st.error(f"请检查起止年份。检索词最多 {constants.SEARCH_MAX_QUERIES} 条，子主题最多同样数量。")
                else:
                    with st.spinner("正在检索并合并结果…"):
                        # run = demo_search if st.session_state["demo"] else search_papers
                        # st.session_state["result"] = run(active)
                        resume_task(tasks, prefix, pending, {"approved": True, "plan": active.model_dump(mode="json")})
            if st.form_submit_button("取消检索"):
                resume_task(tasks, prefix, pending, {"approved": False})
    if values.get("status") == "completed":
        # if "result" in st.session_state:
        #     result = st.session_state["result"]
        reports = values.get("query_results", [])
        issues = [issue for report in reports for issue in report["issues"]]
        for issue in dict.fromkeys([*issues, *values.get("search_notes", [])]):
            st.warning(issue)
        # if not result.succeeded:
        # 所有来源都失败时报告连接问题；只要有来源成功，空候选就表示本轮没有查到论文。
        if not any(report["succeeded"] for report in reports):
            st.error("本次检索未能连接到可用数据源。")
        # elif not result.papers:
        elif not values.get("candidates"):
            st.info("没有符合条件的论文。")
        else:
            st.caption(f"已完成检索 · 补充检索 {values.get('round', 0)} 轮")
            # render_results(result.papers, library)
            render_results([Paper.model_validate(row["paper"]) for row in values["candidates"]], library)
    if values.get("status") == "cancelled":
        st.info("检索任务已取消。")
    show_retry(tasks, prefix, snapshot)
    show_recovery(tasks, prefix, "检索", "f01")


def render_results(papers, library):
    """在候选集合内按年份和来源筛选，并提供收藏目标。

    参数
        papers：当前候选论文。
        library：可写入选中项目的收藏服务。

    返回
        None。渲染筛选条件与论文卡片。
    """
    years = sorted({p.year for p in papers if p.year}, reverse=True)
    sources = sorted({source for paper in papers for source in paper.sources})
    left, right = st.columns(2)
    selected_years = left.multiselect("筛选年份", years)
    selected_sources = right.multiselect("筛选来源", sources)
    # [2026-12-08 · 2026-12-08-1124-parameter-constants] 原参数值保留供核对。
    # project = st.text_input("收藏到项目", max_chars=100, placeholder="输入项目名称").strip()
    # [2026-12-10 · 2026-12-10-1633-confirm-favorite] 原项目名输入与详情卡收藏按钮分开渲染。
    # project = st.text_input("收藏到项目", max_chars=constants.PROJECT_NAME_MAX_CHARS, placeholder="输入项目名称").strip()
    visible = [
        paper for paper in papers
        if (not selected_years or paper.year in selected_years)
        and (not selected_sources or any(source in selected_sources for source in paper.sources))
    ]
    st.caption(f"显示 {len(visible)} / {len(papers)} 篇论文")
    if visible:
        # 表单一次提交论文和项目名，刚输入名称即可直接点击确认。
        by_id = {paper.paper_id: paper for paper in visible}
        with st.form("search:favorite"):
            paper_id = st.selectbox("要收藏的论文", list(by_id), index=0 if len(by_id) == 1 else None,
                                    format_func=lambda key: by_id[key].title,
                                    placeholder="选择一篇论文")
            project = st.text_input("收藏到项目", max_chars=constants.PROJECT_NAME_MAX_CHARS,
                                    placeholder="输入项目名称").strip()
            if st.form_submit_button("确认收藏", type="primary"):
                if paper_id is None:
                    st.warning("请选择要收藏的论文。")
                elif not project:
                    st.warning("请输入项目名称。")
                else:
                    library.save(project, by_id[paper_id])
                    st.success(f"已将《{by_id[paper_id].title}》收藏到「{project}」。")
    for paper in visible:
        # [2026-12-10 · 2026-12-10-1633-confirm-favorite] 收藏操作移至上方表单。
        # show_paper(paper, f"save_{paper.paper_id}", library, project)
        show_paper(paper, f"save_{paper.paper_id}")
