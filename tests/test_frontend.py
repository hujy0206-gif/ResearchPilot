"""在实际前端入口验证 MVP-0 工作流。

模块职责
    使用合成输入和隔离的测试状态执行回归验证。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
from streamlit.testing.v1 import AppTest

from backend.database.project_library import ProjectLibrary
from tests.test_pdf import sample_pdf


class FrontendTests(unittest.TestCase):
    """从真实 Streamlit 页面验证搜索、审批、对照和恢复的集成测试。

    构造参数与字段
        由 unittest 创建，无业务构造参数；断言失败时报告回归。

    构造结果
        FrontendTests 类型的实例。
    """

    def test_streamlit_demo_search_filter_and_save(self):
        """通过正常界面入口完成计划、检索、过滤、保存和读取。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "library.sqlite3"
            with patch.dict(os.environ, {"RESEARCHPILOT_DB": str(path)}):
                # [2026-12-03 · 2026-12-03-1558-project-layout] 前端入口迁移后直接测试第八节指定的路径。
                # app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")).run()
                app.checkbox[0].check()
                app.button[0].click().run()
                # [2026-12-09 · 2026-12-09-1637-integrate-p1] 新会话恢复 F01 的计划审批。
                task_id = app.session_state["search:agent:id"]
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")).run()
                next(item for item in app.text_input if item.label == "恢复检索任务 ID").set_value(task_id)
                app.button(key="FormSubmitter:search:agent:restore-载入").click().run()
                next(b for b in app.button if b.label == "检索论文").click().run()
                self.assertEqual(len(app.expander), 2)
                # [2026-12-10 · 2026-12-10-1633-confirm-favorite] 从结果区的确认表单验证写入。
                # app.multiselect[0].set_value([2025])
                # app.text_input[1].set_value("演示项目").run()
                next(b for b in app.button if b.label == "确认收藏").click().run()
                self.assertTrue(any(w.value == "请选择要收藏的论文。" for w in app.warning))
                app.multiselect[0].set_value([2025]).run()
                self.assertEqual(len(app.expander), 1)
                # next(b for b in app.button if b.label == "加入研究项目").click().run()
                # self.assertEqual(app.selectbox[0].value, "演示项目")
                next(b for b in app.button if b.label == "确认收藏").click().run()
                self.assertTrue(any(w.value == "请输入项目名称。" for w in app.warning))
                self.assertEqual(ProjectLibrary(path).projects(), [])
                next(t for t in app.text_input if t.label == "收藏到项目").set_value("演示项目")
                next(b for b in app.button if b.label == "确认收藏").click().run()
                self.assertEqual(next(s for s in app.selectbox if s.label == "查看项目").value, "演示项目")
                self.assertEqual(len(app.expander), 2)
                self.assertFalse(app.exception)
            self.assertEqual(len(ProjectLibrary(path).papers("演示项目")), 1)

    def test_local_pdf_delete_requires_confirmation(self):
        """仅选择或刷新页面保留附件，确认按钮才真正删除文件。"""
        from backend.tools.paper_documents import PaperDocuments
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            key = PaperDocuments(root / "uploads").save(sample_pdf(), "sample.pdf").paper_id
            with patch.dict(os.environ, {"RESEARCHPILOT_DB": str(root / "library.sqlite3")}):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend/app.py")).run()
                next(s for s in app.selectbox if s.label == "选择要删除的本地 PDF").set_value(key).run()
                self.assertTrue(app.button(key=f"delete:{key}").disabled)
                self.assertTrue((root / "uploads" / f"{key}.pdf").exists())
                app.checkbox(key=f"confirm:{key}").check().run()
                app.button(key=f"delete:{key}").click().run()
                self.assertFalse(app.exception)
                self.assertFalse((root / "uploads" / f"{key}.pdf").exists())

    def test_comparison_upload_question_and_pdf_citation(self):
        """从多文件上传到表格和问答入口验证 F03 实际界面。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
            data = sample_pdf()
            with pymupdf.open(stream=data) as document:
                document.set_metadata({"title": "Cooling Comparison"})
                second = document.tobytes()
            with patch("backend.core.config.PROJECT_ROOT", root), patch.dict(os.environ, {
                "RESEARCHPILOT_DB": str(root / "library.sqlite3"), "DEEPSEEK_API_KEY": "",
                "RESEARCHPILOT_MODELS_DIR": str(root / "models"),
            }):
                app = AppTest.from_file(str(app_path)).run()
                upload = app.file_uploader(key="compare:files")
                upload.upload("first.pdf", data, "application/pdf").upload("second.pdf", second, "application/pdf").run()
                app.button(key="compare:run").click().run()
                self.assertFalse(app.dataframe)
                task_id = app.session_state["compare:agent:id"]
                app = AppTest.from_file(str(app_path)).run()
                next(item for item in app.text_input if item.label == "恢复多论文对照任务 ID").set_value(task_id)
                app.button(key="FormSubmitter:compare:agent:restore-载入").click().run()
                next(button for button in app.button if button.label == "批准多论文对照").click().run()
                self.assertEqual(len(app.dataframe[0].value), 2)
                question = next(item for item in app.text_input if item.label == "关于这些论文的问题")
                question.set_value("What was the benchmark efficiency?")
                next(button for button in app.button if button.label == "检索并回答").click().run()
                question_id = app.session_state["compare:qa:agent:id"]
                app = AppTest.from_file(str(app_path)).run()
                next(item for item in app.text_input if item.label == "恢复跨论文问答任务 ID").set_value(question_id)
                app.button(key="FormSubmitter:compare:qa:agent:restore-载入").click().run()
                next(button for button in app.button if button.label == "批准跨论文问答").click().run()
                self.assertTrue(any("21 percent" in value.value for value in app.text))
                citation = next(button for button in app.button
                                if button.key and button.key.startswith("compare:qa:cite:"))
                citation.click().run()
                self.assertTrue(app.session_state["compare:preview"])
                self.assertFalse(app.exception)

    def test_research_workflow_reloads_saved_plan_and_approves_paper(self):
        """在新 Streamlit 会话恢复任务 ID，再完成计划及全文审批。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
            with patch("backend.core.config.PROJECT_ROOT", root), patch.dict(os.environ, {
                "RESEARCHPILOT_DB": str(root / "library.sqlite3"), "DEEPSEEK_API_KEY": "",
            }):
                app = AppTest.from_file(str(app_path)).run()
                next(item for item in app.text_area if item.label == "研究任务").set_value("精读上传的论文")
                upload = next(item for item in app.file_uploader if item.label.startswith("可选 · 上传"))
                upload.upload("paper.pdf", sample_pdf(), "application/pdf")
                next(button for button in app.button if button.label == "生成研究计划").click().run()
                task_id = app.session_state["workflow:active"]
                fresh = AppTest.from_file(str(app_path)).run()
                next(item for item in fresh.text_input if item.label == "恢复任务 ID").set_value(task_id)
                next(button for button in fresh.button if button.label == "载入任务").click().run()
                next(button for button in fresh.button if button.label == "批准计划").click().run()
                next(button for button in fresh.button if button.label == "批准论文和大纲").click().run()
                self.assertEqual(len(fresh.dataframe[0].value), 1)
                self.assertFalse(fresh.exception)
