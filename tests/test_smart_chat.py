"""验证智能对话的默认路线、模型上下文和真实上传审批。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from backend.agent.smart_chat import ToolChoice, choose_route
from tests.test_pdf import sample_pdf


class SmartChatTests(unittest.TestCase):
    """使用假模型和临时数据库验证页面，避免测试调用公网。"""

    def test_model_and_local_routing(self):
        """优先采用结构化工具选择，断线时仍可识别检索和对照。"""
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = ToolChoice(route="search")
        with patch("backend.agent.smart_chat._model", return_value=model):
            self.assertEqual(choose_route("有没有相关的？", [], []), "search")
        with patch("backend.agent.smart_chat._model", return_value=None):
            self.assertEqual(choose_route("找几篇关于图检索的论文", [], []), "search")
            self.assertEqual(choose_route("比较论文的方法", ["A", "B"], []), "compare")
            self.assertEqual(choose_route("你好", [], []), "general")

    def test_general_history_and_manual_search(self):
        """重开页面还能看到回答，下轮 SDK 收到历史，手选检索会覆盖自动路线。"""
        script = "from frontend.pages.smart_chat import show_smart_chat\nshow_smart_chat()"
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = ToolChoice(route="general")
        model.invoke.return_value = AIMessage(content="这是普通回答。")
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "RESEARCHPILOT_DB": str(Path(temp) / "library.sqlite3")}), patch(
                "backend.agent.smart_chat._model", return_value=model), patch(
                "backend.agent.nodes.workflow_planner.deepseek_settings", return_value=("", "")):
            app = AppTest.from_string(script).run()
            app.chat_input[0].set_value("用一句话解释 BM25").run()
            app = AppTest.from_string(script).run()
            self.assertTrue(any("这是普通回答。" in x.value for x in app.markdown))
            app.chat_input[0].set_value("再简单一点").run()
            messages = model.invoke.call_args.args[0]
            self.assertIn(("ai", "这是普通回答。"), messages)
            app.selectbox(key="smart:mode").select("论文检索").run()
            app.chat_input[0].set_value("retrieval methods").run()
            self.assertTrue(any(x.label == "批准计划" for x in app.button))
            self.assertFalse(app.exception)

    def test_auto_pdf_upload_from_composer(self):
        """上传到聊天输入框后，自动进入单篇问答并把页码回答保存供重开查看。"""
        script = "from frontend.pages.smart_chat import show_smart_chat\nshow_smart_chat()"
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "RESEARCHPILOT_DB": str(Path(temp) / "library.sqlite3")}), patch(
                "backend.agent.smart_chat._model", return_value=None), patch(
                "backend.tools.pdf_tools.deepseek_settings", return_value=("", "")):
            app = AppTest.from_string(script).run()
            app.chat_input[0].upload("solar.pdf", sample_pdf(), "application/pdf").set_value(
                "What was the outdoor benchmark efficiency?").run()
            next(x for x in app.button if x.label == "批准单篇论文问答").click().run()
            self.assertTrue(any("PDF 第 2 页" in x.value for x in app.markdown))
            app = AppTest.from_string(script).run()
            self.assertTrue(app.multiselect(key="smart:materials").options)
            self.assertFalse(app.exception)

    def test_compare_mode_needs_distinct_pdfs(self):
        """同一 PDF 重复上传不能凑足对照，合法材料触发原图审批。"""
        import pymupdf

        script = "from frontend.pages.smart_chat import show_smart_chat\nshow_smart_chat()"
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "RESEARCHPILOT_DB": str(Path(temp) / "library.sqlite3")}):
            first = sample_pdf()
            with pymupdf.open(stream=first) as pdf:
                pdf.set_metadata({"title": "Replication Study"})
                second = pdf.tobytes()
            app = AppTest.from_string(script).run()
            app.selectbox(key="smart:mode").select("论文对照").run()
            app.chat_input[0].upload("one.pdf", first, "application/pdf").upload(
                "duplicate.pdf", first, "application/pdf").set_value("比较实验").run()
            self.assertTrue(any("至少 2 份不同" in x.value for x in app.error))
            app.chat_input[0].upload("one.pdf", first, "application/pdf").upload(
                "two.pdf", second, "application/pdf").set_value("比较实验").run()
            self.assertTrue(any(x.label == "批准多论文对照" for x in app.button))
            self.assertFalse(app.exception)
