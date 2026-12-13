"""使用可重复生成的两页 PDF 验证提取、分析、问答及引用定位。

模块职责
    使用合成输入和隔离的测试状态执行回归验证。
"""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from streamlit.testing.v1 import AppTest

from backend.ingestion.pdf_parser import PDFReadError, parse_pdf, render_pdf_page
from backend.tools.pdf_tools import ChatDeepSeek, DraftAnswer, analyze_paper, answer_paper


def sample_pdf() -> bytes:
    """生成两页测试论文，印刷页标签与物理页码有意不同。

    参数
        无显式参数。

    返回
        生成的 PDF 字节。
    """
    with pymupdf.open() as doc:
        doc.set_page_labels([{"startpage": 0, "style": "D", "firstpagenum": 10}])
        page = doc.new_page()
        page.insert_text((55, 48), "A Pilot Study of Solar Panels", fontsize=21)
        page.insert_text((55, 92), "Abstract: Can cooling improve panel efficiency?")
        page.insert_text((55, 126), "1. Introduction", fontsize=15)
        page.insert_text((55, 148), "We asked whether passive cooling increased energy output.")
        page.insert_text((55, 182), "2. Methods", fontsize=15)
        page.insert_text((55, 204), "Twelve panels were randomly assigned to two groups.")
        page = doc.new_page()
        page.insert_text((55, 60), "3. Experiments", fontsize=15)
        page.insert_text((55, 83), "The outdoor benchmark recorded an efficiency of 21 percent.")
        for y in (100, 130, 160, 190):
            page.draw_line((50, y), (360, y))
        for x in (50, 200, 360):
            page.draw_line((x, 100), (x, 190))
        for y, left, right in ((122, "Group", "Efficiency"), (152, "Passive", "21%"),
                               (182, "Control", "18%")):
            page.insert_text((60, y), left)
            page.insert_text((210, y), right)
        page.insert_text((55, 234), "4. Conclusion", fontsize=15)
        page.insert_text((55, 257), "Passive cooling improved efficiency in the pilot.")
        page.insert_text((55, 297), "References", fontsize=15)
        page.insert_text((55, 320), "XYZNOREF is an unrelated reference marker.")
        return doc.tobytes()


class PDFTests(unittest.TestCase):
    """验证解析、引用核查、模型回退和 PDF 阅读交互。

    构造参数与字段
        复用测试生成的合成 PDF 与临时数据库。由 unittest 管理生命周期。

    构造结果
        PDFTests 类型的实例。
    """

    def setUp(self):
        # 每项测试使用独立配置目录，避免读取工作区实际密钥并发起联网请求。
        """准备临时配置目录，隔离本机凭据与测试依赖。

        参数
            无显式参数。

        返回
            None。将临时资源绑定到测试或测试类生命周期。
        """

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("backend.core.config.PROJECT_ROOT", root))

    def setUp(self):
        # PDF 测试只使用临时配置和测试密钥，避免读取项目的真实凭据。
        """准备临时配置目录，隔离本机凭据与测试依赖。

        参数
            无显式参数。

        返回
            None。将临时资源绑定到测试或测试类生命周期。
        """

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("backend.core.config.PROJECT_ROOT", root))

    @classmethod
    def setUpClass(cls):
        """一次性准备真实 PDF 字节和解析结果。

        参数
            无显式参数。

        返回
            None。将临时资源绑定到测试或测试类生命周期。
        """

        cls.data = sample_pdf()
        cls.paper = parse_pdf(cls.data, "test-name.pdf")

    def test_extract_sections_table_and_original_page(self):
        """核对标题、摘要、章节、表格和物理页预览。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        self.assertEqual(self.paper.title, "A Pilot Study of Solar Panels")
        self.assertEqual(self.paper.abstract, "Can cooling improve panel efficiency?")
        methods = [c for c in self.paper.chunks if c.kind == "methods"]
        self.assertEqual(methods[0].page_start, 1)
        self.assertEqual(self.paper.tables[0].page, 2)
        self.assertEqual(self.paper.tables[0].rows[1], ("Passive", "21%"))
        self.assertTrue(any(c.chunk_type == "table" and "Passive | 21%" in c.content
                            for c in self.paper.chunks))
        self.assertTrue(render_pdf_page(self.data, 2).startswith(b"\x89PNG\r\n\x1a\n"))

    def test_reject_invalid_encrypted_and_identify_empty(self):
        """核对破损、加密和无正文 PDF 的异常或提示。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with self.assertRaises(PDFReadError):
            parse_pdf(b"not a PDF", "bad.pdf")
        with pymupdf.open() as doc:
            doc.new_page()
            empty = doc.tobytes()
            locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                                 owner_pw="owner", user_pw="test")
        with self.assertRaisesRegex(PDFReadError, "密码"):
            parse_pdf(locked, "locked.pdf")
        blank = parse_pdf(empty, "blank.pdf")
        self.assertFalse(blank.chunks)
        self.assertIn("OCR", blank.warnings[0])

    def test_offline_analysis_and_question_ignore_references(self):
        """核对离线答案以原文为证据并排除参考文献。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            analysis = analyze_paper(self.paper)
            result = answer_paper(self.paper, "What was the benchmark efficiency?")
            self.assertFalse(answer_paper(self.paper, "XYZNOREF").claims)
        self.assertEqual({c.category for c in analysis.claims},
                         {"research_problem", "methodology", "experiments", "conclusion"})
        self.assertEqual(result.claims[0].chunk.page_start, 2)
        self.assertIn("21 percent", result.claims[0].quote)

    def test_validate_model_claim_ids_and_verbatim_quotes(self):
        """核对引文不存在或片段 ID 伪造的模型结论会被过滤。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        def generate(_, chunks):
            """构造同时含可信和虚构引文的模型草稿。

            参数
                _：测试中忽略的任务描述。
                chunks：候选原文片段。

            返回
                包含有效及无效候选结论的 DraftAnswer。
            """

            chunk = next(c for c in chunks if "21 percent" in c.content)
            return DraftAnswer(claims=[
                {"category": "answer", "statement": "Efficiency was 21 percent.",
                 "chunk_id": chunk.chunk_id, "quote": "an efficiency of 21 percent"},
                {"category": "answer", "statement": "Invented quote.", "chunk_id": chunk.chunk_id,
                 "quote": "efficiency of 99 percent"},
                {"category": "answer", "statement": "Invented ID.", "chunk_id": "fake",
                 "quote": "an efficiency of 21 percent"},
            ])
        result = answer_paper(self.paper, "What was the efficiency?", generate)
        self.assertEqual(len(result.claims), 1)
        self.assertIn("2 条", result.notice)
        self.assertEqual(result.claims[0].chunk.page_start, 2)

    def test_deepseek_json_pipeline(self):
        """模拟 DeepSeek 请求，核对结构化阅读输出和 JSON 调用模式。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        model_message = ChatResult(generations=[ChatGeneration(message=AIMessage(content='{"claims":[]}'))])
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-key"}):
            with patch.object(ChatDeepSeek, "_generate", return_value=model_message) as generate:
                result = answer_paper(self.paper, "What was the benchmark efficiency?")
        self.assertEqual(result.claims, ())
        self.assertIsNone(result.notice)
        self.assertEqual(generate.call_args.kwargs["response_format"], {"type": "json_object"})

    def test_qa_cap_keeps_top_bm25_hit_after_merging(self):
        """核对压缩证据预算时仍保留排名最高的 BM25 候选。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        generator = unittest.mock.Mock(return_value=DraftAnswer(claims=[]))
        with patch("backend.core.constants.QA_MAX_MERGED_CHUNKS", 1):
            answer_paper(self.paper, "What was the benchmark efficiency?", generator)
        evidence = generator.call_args.args[1]
        self.assertEqual(len(evidence), 1)
        self.assertIn("21 percent", evidence[0].content)

    def test_auth_failure_keeps_local_evidence(self):
        """核对认证失败保留原文证据，且界面不暴露模型服务的异常正文。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        error = RuntimeError("private provider response")
        error.status_code = 401
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-key"}):
            with patch("backend.tools.pdf_tools._deepseek", side_effect=error):
                result = answer_paper(self.paper, "What was the benchmark efficiency?")
        self.assertIn("401", result.notice)
        self.assertNotIn("private provider response", result.notice)
        self.assertEqual(result.claims[0].chunk.page_start, 2)

    def test_ui_upload_analysis_answer_and_jump(self):
        """验证单篇阅读入口的上传、审批、恢复与原页导航。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with tempfile.TemporaryDirectory() as temporary:
            app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
            db = Path(temporary) / "library.sqlite3"
            with patch.dict(os.environ, {"RESEARCHPILOT_DB": str(db), "DEEPSEEK_API_KEY": ""}):
                app = AppTest.from_file(str(app_path)).run()
                app.file_uploader[0].upload("paper.pdf", self.data, "application/pdf").run()
                self.assertTrue(any(x.value == self.paper.title for x in app.header))
                next(b for b in app.button if b.label == "分析论文").click().run()
                # [2026-12-09 · 2026-12-09-1637-integrate-p1] 分析先审批，再运行工具。
                self.assertNotIn("reader:analysis", app.session_state)
                next(b for b in app.button if b.label == "批准单篇论文分析").click().run()
                app.text_input(key="reader:question").set_value("What was the benchmark efficiency?")
                next(b for b in app.button if b.label == "查找答案").click().run()
                task_id = app.session_state["f02:agent:id"]
                app = AppTest.from_file(str(app_path)).run()
                next(item for item in app.text_input if item.label == "恢复单篇阅读任务 ID").set_value(task_id)
                app.button(key="FormSubmitter:f02:agent:restore-载入").click().run()
                next(b for b in app.button if b.label == "批准单篇论文问答").click().run()
                app.button(key="reader:answer:answer:0").click().run()
                self.assertEqual(app.number_input(key="reader:page").value, 2)
                self.assertFalse(app.exception)
