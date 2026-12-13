"""启动 ResearchPilot Streamlit 工作台。

模块职责
    定义 Streamlit 主入口，组装检索、阅读、收藏、对照和任务页面。
"""

import streamlit as st

from backend.core.config import load_config
from backend.database.checkpoint import ResearchTasks
from backend.database.project_library import ProjectLibrary
from frontend.components.workspace_ui import apply_workspace_style, show_banner
from frontend.pages.comparison import show_comparison
from frontend.pages.library import show_library
from frontend.pages.paper_reader import show_paper_reader
from frontend.pages.research import show_research
from frontend.pages.workflow import show_workflow
from frontend.pages.research_chat import show_chat
from frontend.pages.smart_chat import show_smart_chat


def show_workspace():
    # [2026-12-08 · 2026-12-08-1216-research-workflow] 保留原三标签页入口供核对。
    # """连接检索、收藏和单篇论文阅读。"""
    # library = ProjectLibrary(load_config())
    """组装检索、阅读、对照及可恢复工作流。

    参数
        无显式参数。

    返回
        None。在当前会话内渲染各功能标签页及其本地服务。
    """
    database_path = load_config()
    library = ProjectLibrary(database_path)
    tasks = ResearchTasks(database_path.parent)
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # st.title("ResearchPilot")
    show_banner("论文研究工作台", "检索学术论文、核对原文证据，并把结果整理到研究项目。")
    # search_tab, project_tab, reader_tab = st.tabs(["论文检索", "研究项目", "论文阅读"])
    search_tab, project_tab, reader_tab, comparison_tab, workflow_tab = st.tabs(
        ["论文检索", "研究项目", "论文阅读", "多论文对照", "研究工作流"]
    )
    with search_tab:
        # [2026-12-09 · 2026-12-09-1637-integrate-p1] 三个功能页统一使用任务服务。
        # show_research(library)
        show_research(library, tasks)
    with project_tab:
        show_library(library)
    with reader_tab:
        # show_paper_reader()
        show_paper_reader(tasks)
    with comparison_tab:
        # show_comparison(database_path.parent)
        show_comparison(tasks)
    with workflow_tab:
        show_workflow(database_path.parent)


def main():
    """注册单一工作台，以标签页组织检索和收藏。

    参数
        无显式参数。

    返回
        None。设置页面标题、路由及工作台入口。
    """
    # [2026-12-11 · 2026-12-11-2105-workspace-ui] 保留原界面实现供核对。
    # st.set_page_config(page_title="ResearchPilot", page_icon="📚")
    st.set_page_config(page_title="ResearchPilot", page_icon="📚", layout="wide")
    apply_workspace_style()
    # 显式路由避免 Streamlit 将 frontend/pages 中的渲染模块视作独立脚本。
    # [2026-12-10 · 2026-12-10-1840-research-chat] 保留原工作台为默认入口。
    # st.navigation([st.Page(show_workspace, title="ResearchPilot")], position="hidden").run()
    # [2026-12-11 · 2026-12-11-2119-smart-chat] 保留双入口导航供核对。
    # st.navigation([st.Page(show_workspace, title="研究工作台"),
    # st.Page(show_chat, title="研究对话", url_path="chat")]).run()
    st.navigation([st.Page(show_workspace, title="研究工作台"),
                   st.Page(show_chat, title="研究对话", url_path="chat"),
                   st.Page(show_smart_chat, title="智能对话", url_path="assistant")]).run()


if __name__ == "__main__":
    main()

