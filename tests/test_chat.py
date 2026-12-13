"""用隔离数据库与真实任务图验证研究对话的上下文、审批、恢复和项目边界。"""

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from backend.database.chat_memory import ChatMemory
from backend.database.checkpoint import ResearchTasks
from backend.database.project_library import ProjectLibrary
from backend.tools.paper_documents import describe_upload
from frontend.pages.research_chat import result_text
from tests.test_pdf import sample_pdf


class ChatTests(unittest.TestCase):
    """覆盖本机偏好、项目记忆、检查点以及聊天页面的实际提交。"""

    def test_projects_and_document_followup(self):
        """新服务可凭项目历史继续追问，重复提交和跨项目读取受到限制。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "library.sqlite3"
            library = ProjectLibrary(path)
            a, b = [library.create_project(name) for name in ("甲", "乙")]
            memory, tasks = ChatMemory(path), ResearchTasks(path.parent)
            item = describe_upload(tasks.documents.save(sample_pdf(), "solar.pdf"))
            task = tasks.new_id()
            memory.begin(a, task, "太阳能基准实验")
            with self.assertRaises(sqlite3.IntegrityError):
                memory.begin(a, tasks.new_id(), "重复")
            with patch("backend.tools.pdf_tools.deepseek_settings", return_value=("", "")):
                tasks.start(task, "outdoor benchmark efficiency", "read", [item], feature="f02", action="answer")
                pending = ResearchTasks(path.parent).snapshot(task).interrupts[0]
                tasks.resume(task, pending.id, {"approved": True})
            reply, summary, items = result_text(tasks.snapshot(task).values)
            self.assertIn("PDF 第 2 页", reply)
            memory.finish(a, task, reply, summary, items)
            memory = ChatMemory(path)
            self.assertIn("太阳能基准实验", memory.topic(a, "哪种方法？", True))
            self.assertNotIn("太阳能", memory.topic(a, "新话题", False))
            self.assertEqual(memory.history(b), [])
            self.assertFalse(memory.materials(b))
            self.assertTrue(memory.materials(a))
            memory.preference("简短回答")
            self.assertIn("简短回答", ChatMemory(path).topic(b, "新话题", True))
            self.assertNotIn("太阳能", memory.topic(b, "哪种方法？", True))
            memory.preference("")
            self.assertEqual(memory.preference(), "")

    def test_chat_page_approval_and_reopen(self):
        """以新会话恢复演示检索审批，确认回复和论文不会显示在另一个项目。"""
        script = "from frontend.pages.research_chat import show_chat\nshow_chat()"
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "RESEARCHPILOT_DB": str(Path(temp) / "library.sqlite3")}):
            app = AppTest.from_string(script).run()
            next(x for x in app.text_input if x.label == "新项目名称").set_value("对话甲")
            next(x for x in app.button if x.label == "创建或打开项目").click().run()
            next(x for x in app.selectbox if x.label == "本轮操作").select("检索论文").run()
            next(x for x in app.checkbox if x.label == "使用离线演示数据").check()
            app.chat_input[0].set_value("查找多模态论文").run()
            app = AppTest.from_string(script).run()
            next(x for x in app.button if x.label == "批准计划").click().run()
            self.assertTrue(any("离线演示" in x.value for x in app.text))
            next(x for x in app.text_input if x.label == "新项目名称").set_value("对话乙")
            next(x for x in app.button if x.label == "创建或打开项目").click().run()
            self.assertFalse(app.chat_message)
            self.assertFalse(app.exception)

    def test_chat_followup_uses_approved_material_and_context(self):
        """直接在聊天页面复用刚读过的 PDF；校验下一次图调用实际收到的背景。"""
        from backend.agent.nodes.workflow_planner import _fallback

        script = "from frontend.pages.research_chat import show_chat\nshow_chat()"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "library.sqlite3"
            ProjectLibrary(path).create_project("阅读")
            with patch.dict(os.environ, {"RESEARCHPILOT_DB": str(path)}), patch(
                    "backend.tools.pdf_tools.deepseek_settings", return_value=("", "")):
                app = AppTest.from_string(script).run()
                next(x for x in app.selectbox if x.label == "本轮操作").select("单篇精读").run()
                app.file_uploader[0].upload("solar.pdf", sample_pdf(), "application/pdf").run()
                app.chat_input[0].set_value("精读太阳能实验").run()
                next(x for x in app.button if x.label == "批准单篇论文分析").click().run()
                next(x for x in app.selectbox if x.label == "本轮操作").select("单篇追问").run()
                self.assertEqual(len(app.multiselect[0].value), 1)
                app.chat_input[0].set_value("What was the outdoor benchmark efficiency?").run()
                memory = ChatMemory(path)
                task = memory.history("阅读")[-1]["task"]
                topic = ResearchTasks(path.parent).snapshot(task).values["topic"]
                self.assertIn("精读太阳能实验", topic)
                self.assertFalse(any("精读太阳能实验" in q for q in _fallback(topic, "search", 0).queries))
                next(x for x in app.button if x.label == "批准单篇论文问答").click().run()
                self.assertIn("PDF 第 2 页", memory.history("阅读")[-1]["reply"])
                self.assertFalse(app.exception)

    def test_compare_then_resume_workflow(self):
        """同一项目中对比两份 PDF，再用相同项目材料完成工作流的两次审批。"""
        import pymupdf

        script = "from frontend.pages.research_chat import show_chat\nshow_chat()"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "library.sqlite3"
            ProjectLibrary(path).create_project("对照")
            with patch("backend.core.config.PROJECT_ROOT", root), patch.dict(os.environ, {
                    "RESEARCHPILOT_DB": str(path), "DEEPSEEK_API_KEY": "",
                    "RESEARCHPILOT_MODELS_DIR": str(root / "models")}):
                first = sample_pdf()
                with pymupdf.open(stream=first) as pdf:
                    pdf.set_metadata({"title": "Second test paper"})
                    second = pdf.tobytes()
                app = AppTest.from_string(script).run()
                next(x for x in app.selectbox if x.label == "本轮操作").select("多篇对比").run()
                app.file_uploader[0].upload("first.pdf", first, "application/pdf").upload(
                    "second.pdf", second, "application/pdf").run()
                app.chat_input[0].set_value("比较两篇论文").run()
                next(x for x in app.button if x.label == "批准多论文对照").click().run()
                memory = ChatMemory(path)
                self.assertIn("实验指标与结果", memory.history("对照")[-1]["reply"])
                ids = list(memory.materials("对照"))
                self.assertEqual(len(ids), 2)
                app.multiselect[0].set_value(ids).run()
                app.chat_input[0].set_value("对比这两篇论文").run()
                next(x for x in app.button if x.label == "批准计划").click().run()
                app = AppTest.from_string(script).run()
                next(x for x in app.button if x.label == "批准论文和大纲").click().run()
                self.assertIn("已确认的大纲", memory.history("对照")[-1]["reply"])
                self.assertFalse(app.exception)
