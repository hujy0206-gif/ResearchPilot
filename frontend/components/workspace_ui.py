"""研究工作台共享的页面标题与样式，不参与数据读取和任务执行。"""

from html import escape
from pathlib import Path

import streamlit as st


def apply_workspace_style() -> None:
    """加载仓库内的样式。资源路径相对于本模块，独立于启动目录。"""
    css = Path(__file__).with_name("workspace.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def show_banner(title: str, description: str, *, eyebrow: str = "ResearchPilot") -> None:
    """输出主标题与一行操作说明。动态项目名称在进入 HTML 前转义。"""
    st.html(
        '<header class="rp-banner">'
        f'<p class="rp-eyebrow">{escape(eyebrow)}</p>'
        f'<h1>{escape(title)}</h1>'
        f'<p class="rp-description">{escape(description)}</p>'
        '</header>'
    )
