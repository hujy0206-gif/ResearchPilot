"""覆盖 MVP-0 的服务边界、失败回退与 Streamlit 用户流程。

模块职责
    使用合成输入和隔离的测试状态执行回归验证。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from langchain_core.messages import AIMessage
from langchain_core.exceptions import ModelConnectionError
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ValidationError

# [2026-12-03 · 2026-12-03-1558-project-layout] 原聚合导入拆分为被测模块。
# from researchpilot import (
#     ChatDeepSeek, Paper, ProjectLibrary, SearchPlan, fuse, plan_search, search_papers,
# )
from backend.agent.nodes.planner import plan_search
from backend.agent.nodes.search import search_papers
from backend.agent.search_plan import SearchPlan
from backend.core.config import deepseek_settings, load_config
from backend.core.llm import ChatDeepSeek
from backend.database.paper import Paper
from backend.database.project_library import ProjectLibrary
from backend.retrieval.fusion import fuse


class SearchTests(unittest.TestCase):
    """验证检索计划、来源合并、模型回退及收藏。

    构造参数与字段
        使用临时配置和模拟 API 响应。由 unittest 管理生命周期。

    构造结果
        SearchTests 类型的实例。
    """

    def setUp(self):
        # 用独立配置目录，避免测试密钥与工作区的真实 .env 混用。
        """把测试的项目根目录切换到隔离的临时位置。

        参数
            无显式参数。

        返回
            None。将临时资源绑定到测试或测试类生命周期。
        """

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("backend.core.config.PROJECT_ROOT", root))

    def test_deepseek_reads_replaced_dotenv_key_in_same_process(self):
        """验证同一进程再次读取时能采用新保存的密钥。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ):
            os.environ.pop("DEEPSEEK_API_KEY", None)
            os.environ.pop("DEEPSEEK_MODEL", None)
            root = Path(temporary)
            env_file = root / ".env"
            env_file.write_text("DEEPSEEK_API_KEY=first-test-key\n", encoding="utf-8")
            with patch("backend.core.config.PROJECT_ROOT", root):
                load_config()
                self.assertEqual(deepseek_settings()[0], "first-test-key")
                env_file.write_text("DEEPSEEK_API_KEY=second-test-key\n", encoding="utf-8")
                self.assertEqual(deepseek_settings()[0], "second-test-key")
                os.environ["DEEPSEEK_API_KEY"] = "explicit-test-key"
                # [2026-12-07 · 2026-12-07-2038-fix-deepseek-401] 非空的项目密钥优先。
                # self.assertEqual(deepseek_settings()[0], "explicit-test-key")
                self.assertEqual(deepseek_settings()[0], "second-test-key")
                env_file.write_text("DEEPSEEK_API_KEY=\n", encoding="utf-8")
                self.assertEqual(deepseek_settings()[0], "explicit-test-key")

    def test_planner_connection_error_keeps_editable_plan(self):
        """验证规划连接异常时仍有可修改的本地计划。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-key"}):
            with patch.object(ChatDeepSeek, "_generate", side_effect=ModelConnectionError("private details")):
                plan, notice = plan_search("薄膜太阳能电池")
        self.assertEqual(plan.queries, ["薄膜太阳能电池"])
        self.assertIn("连接 DeepSeek 失败", notice)
        self.assertNotIn("private details", notice)

    def test_plan_validation_and_no_key_fallback(self):
        """验证计划字段校验和无密钥时的回退方式。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with self.assertRaises(ValidationError):
            SearchPlan(queries=["   "])
        with self.assertRaises(ValidationError):
            SearchPlan(queries=["research"], start_year=2025, end_year=2024)
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            plan, warning = plan_search("多模态模型")
        self.assertEqual(plan.queries, ["多模态模型"])
        self.assertIn("API Key", warning)

    def test_langchain_parses_deepseek_json(self):
        """以模拟模型响应验证检索计划 JSON 的解析。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        response = ChatResult(generations=[ChatGeneration(message=AIMessage(
            content='{"queries":["vision language models"],"start_year":2024,"end_year":2026}'
        ))])
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test-key"}):
            with patch.object(ChatDeepSeek, "_generate", return_value=response) as generate:
                plan, warning = plan_search("近三年多模态模型")
        self.assertIsNone(warning)
        self.assertEqual(plan.start_year, 2024)
        self.assertEqual(generate.call_args.kwargs["response_format"], {"type": "json_object"})

    def test_sources_map_filter_and_merge(self):
        """模拟真实接口协议，同时检查一条不合规记录不影响有效响应。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """
        def respond(request):
            """根据请求来源返回相应的模拟数据或限流响应。

            参数
                request：模拟 HTTP 传输收到的请求。

            返回
                按请求数据源构造的 HTTP 响应。
            """

            if request.url.host == "export.arxiv.org":
                return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
            if request.url.host == "api.semanticscholar.org":
                self.assertEqual(request.url.params["year"], "2024-2025")
                return httpx.Response(200, json={"data": [
                    {"paperId": "s1", "title": "Example", "year": 2025,
                     "externalIds": {"DOI": "https://doi.org/10.123/example"},
                     "url": "https://www.semanticscholar.org/paper/s1"},
                    {"paperId": "old", "title": "Old Record", "year": 2023},
                    {"paperId": "broken"},
                ]})
            self.assertIn("from_publication_date:2024-01-01", request.url.params["filter"])
            return httpx.Response(200, json={"results": [{
                "id": "https://openalex.org/W1", "title": "Example", "publication_year": 2025,
                "doi": "10.123/example", "abstract_inverted_index": {"paper": [1], "One": [0]},
            }]})

        real_client = httpx.Client
        with patch("backend.tools.academic_search.httpx.Client", side_effect=lambda **kw: real_client(
            transport=httpx.MockTransport(respond), **kw
        )):
            result = search_papers(SearchPlan(queries=["example"], start_year=2024, end_year=2025))
        # [2026-12-08 · 2026-12-08-1216-research-workflow] arXiv 空结果也算请求成功。
        # self.assertEqual(result.succeeded, 2)
        self.assertEqual(result.succeeded, 3)
        self.assertEqual(len(result.issues), 1)
        self.assertEqual(len(result.papers), 1)
        self.assertEqual(result.papers[0].abstract, "One paper")
        self.assertEqual(result.papers[0].sources, ["Semantic Scholar", "OpenAlex"])

    def test_limit_preserves_other_source(self):
        """验证某一数据源限流后仍保留其他来源的成功结果。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        def respond(request):
            """根据请求来源返回相应的模拟数据或限流响应。

            参数
                request：模拟 HTTP 传输收到的请求。

            返回
                按请求数据源构造的 HTTP 响应。
            """

            if request.url.host == "export.arxiv.org":
                return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom"/>')
            if request.url.host == "api.semanticscholar.org":
                return httpx.Response(429)
            return httpx.Response(200, json={"results": []})

        real_client = httpx.Client
        with patch("backend.data_sources.arxiv.sleep"), patch(
            "backend.tools.academic_search.httpx.Client", side_effect=lambda **kw: real_client(
                transport=httpx.MockTransport(respond), **kw
            )
        ):
            result = search_papers(SearchPlan(queries=["one", "two"]))
        # [2026-12-08 · 2026-12-08-1216-research-workflow] 两个可用数据源各完成两条查询。
        # self.assertEqual(result.succeeded, 2)
        self.assertEqual(result.succeeded, 4)
        self.assertEqual(len(result.issues), 1)
        self.assertIn("429", result.issues[0])

    def test_title_matching_keeps_distinct_publication_versions(self):
        """验证标题类似的正式版与预印本可以独立保存。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        common = {"title": "A Study", "authors": ["A. Smith"], "year": 2025, "sources": ["Test"]}
        published = Paper(paper_id="s2:1", doi="10.123/pub", **common)
        mirror = Paper(paper_id="openalex:W1", **{**common, "title": "A study!"})
        preprint = Paper(paper_id="openalex:W2", doi="10.48550/arxiv.2501.00001", **common)
        self.assertEqual(len(fuse([(published, 1), (mirror, 1), (preprint, 1)])), 2)

    def test_library_persists_and_isolates_projects(self):
        """验证同一论文的更新和不同项目的收藏隔离。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "library.sqlite3"
            library = ProjectLibrary(path)
            paper = Paper(paper_id="s2:1", title="Test", sources=["Test"], doi="10.123/example")
            library.save("Alpha", paper)
            library.save("Alpha", paper.model_copy(update={"paper_id": "openalex:W1", "title": "Updated"}))
            library.save("Beta", paper)
            reopened = ProjectLibrary(path)
            self.assertEqual(reopened.projects(), ["Alpha", "Beta"])
            self.assertEqual([p.title for p in reopened.papers("Alpha")], ["Updated"])
            self.assertEqual([p.title for p in reopened.papers("Beta")], ["Test"])

    def test_result_cap_applies_after_merging_duplicate_hits(self):
        """验证先合并重复命中再限制结果数。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        other = Paper(paper_id="other", title="Other", sources=["Test"])
        first = Paper(paper_id="first", title="Top", sources=["Semantic Scholar"], doi="10.123/top")
        duplicate = Paper(paper_id="duplicate", title="Top", sources=["OpenAlex"], doi=first.doi)
        with patch("backend.core.constants.SEARCH_MAX_MERGED_PAPERS", 1):
            merged = fuse([(other, 3), (first, 2), (duplicate, 2)])
        self.assertEqual([paper.paper_id for paper in merged], ["first"])
        self.assertEqual(merged[0].sources, ["Semantic Scholar", "OpenAlex"])
