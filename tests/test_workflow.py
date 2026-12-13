"""覆盖 arXiv、F03 证据、Chroma 隔离和可恢复的研究工作流。

模块职责
    使用合成输入和隔离的测试状态执行回归验证。
"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from backend.agent.graph import build_graph
from backend.agent.nodes.search import SearchResult
from backend.agent.nodes.workflow_planner import WorkflowPlan
from backend.agent.search_plan import SearchPlan
from backend.core import constants
from backend.data_sources.arxiv import arxiv_paper, entries, request_page
from backend.database.paper import Paper
from backend.ingestion.chunker import PaperChunk
from backend.retrieval.fusion import fuse
from backend.retrieval.hybrid import hybrid_retrieve
from backend.retrieval.reranker import _encoder as rerank_encoder
from backend.retrieval.vector_store import dense_retrieve
from backend.tools.comparison import Study, analyze_study, comparison_row
from backend.tools.paper_documents import PaperDocuments
from backend.tools.paper_documents import describe_upload
from backend.tools.pdf_tools import EvidenceClaim, ReadingResult
from tests.test_pdf import sample_pdf

_ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2401.12345v2</id><title>Solar Paper</title>
  <published>2024-01-19T12:05:00Z</published><summary> A useful abstract. </summary>
  <author><name>Researcher</name></author></entry></feed>"""


def _paper(index: int) -> Paper:
    """生成可确定来源和引用的合成论文。

    参数
        index：用于区分论文标识、标题及链接的测试序号。

    返回
        合成 Paper 对象。
    """
    return Paper(paper_id=f"test:{index}", title=f"Paper {index}", sources=["Test"],
                 abstract="The purpose was to evaluate the model. Its accuracy was 91 percent.",
                 year=2024, paper_url=f"https://example.org/{index}")


def _plan(topic, mode, _count):
    """让工作流测试独立于线上模型，同时覆盖多查询任务。

    参数
        topic：研究目标。
        mode：测试指定的路线。
        _count：此替身忽略的附件数。

    返回
        确定性的 WorkflowPlan 及空错误提示。
    """
    return WorkflowPlan(mode=mode, objective=topic, queries=["solar panels", "panel cooling"]), None


class WorkflowTests(unittest.TestCase):
    """验证三源适配、混合检索和可暂停的 LangGraph 路径。

    构造参数与字段
        使用合成论文和临时检查点。由 unittest 管理生命周期。

    构造结果
        WorkflowTests 类型的实例。
    """

    def setUp(self):
        """创建隔离的测试目录并替换模型配置。

        参数
            无显式参数。

        返回
            None。将临时资源绑定到测试或测试类生命周期。
        """

        self.path = Path(self.enterContext(TemporaryDirectory(ignore_cleanup_errors=True)))
        self.enterContext(patch("backend.core.config.PROJECT_ROOT", self.path))
        self.enterContext(patch("backend.tools.pdf_tools.deepseek_settings", return_value=("", "test")))

    def test_arxiv_query_normalizes_version_and_preserves_published_version(self):
        """验证 arXiv 参数、版本去重与正式版保留。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        def respond(request):
            """模拟 arXiv Atom 响应并核查请求格式。

            参数
                request：传给 arXiv 的模拟 HTTP 请求。

            返回
                以合成 Atom 数据为正文的 HTTP 响应。
            """

            self.assertEqual(request.url.host, "export.arxiv.org")
            self.assertIn("202401010000 TO 202412312359", request.url.params["search_query"])
            self.assertEqual(int(request.url.params["max_results"]), constants.SEARCH_RESULTS_PER_SOURCE_QUERY)
            return httpx.Response(200, content=_ATOM)

        # 复用 HTTP 连接并统一应用超时。
        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            page = request_page(client, "solar panels", SearchPlan(queries=["solar panels"],
                               start_year=2024, end_year=2024))
        preprint = arxiv_paper(entries(page.content)[0])
        self.assertEqual(preprint.arxiv_id, "2401.12345")
        self.assertTrue(preprint.pdf_url.endswith("2401.12345v2"))
        self.assertEqual(preprint.year, 2024)
        duplicate = preprint.model_copy(update={"paper_id": "s2:1", "doi": None, "arxiv_id": "2401.12345v1"})
        published = preprint.model_copy(update={"paper_id": "openalex:W1", "doi": "10.1000/published"})
        self.assertEqual(len(fuse([(duplicate, 1), (preprint, 1), (published, 1)])), 2)

    def test_abstract_row_never_invents_pdf_page_or_missing_metric(self):
        """验证摘要证据保留源信息，缺失字段与物理页码不会被填造。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        paper = _paper(1).model_copy(update={"abstract": "The research objective was to study shading."})
        study = Study(paper)
        row = comparison_row(study, analyze_study(study))
        self.assertEqual(row["scope"], "摘要")
        self.assertFalse(row["claims"]["metric"])
        claim = row["claims"]["problem"][0]
        self.assertEqual(claim["chunk"]["page_start"], 0)
        self.assertEqual(claim["chunk"]["source"], "abstract")

    def test_reranker_uses_cuda_half_precision_or_cpu_default(self):
        """覆盖两种设备的真实构造参数，避免重排器重新固定使用 CPU。"""
        import torch

        with patch("sentence_transformers.CrossEncoder") as build:
            for available, device in ((True, "cuda"), (False, "cpu")):
                with self.subTest(device=device), patch.object(torch.cuda, "is_available", return_value=available):
                    path = self.path / device
                    rerank_encoder.__wrapped__(path)
                    build.assert_called_with(str(path), device=device, local_files_only=True,
                                             max_length=constants.RERANK_MAX_TOKENS,
                                             model_kwargs={"torch_dtype": torch.float16} if available else {})

    def test_chroma_persists_vectors_and_limits_to_selected_papers(self):
        """验证向量复用以及按本次批准论文过滤结果。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        first = PaperChunk("p1", "c1", "Methods", "methods", 1, 1, "text", "solar panel")
        second = replace(first, paper_id="p2", chunk_id="c2", content="lunar rover")

        def embed(texts):
            """按输入内容生成确定性的测试向量。

            参数
                texts：交给向量索引的待编码字符串列表。

            返回
                逐条对应的二维合成向量列表。
            """

            return [[1.0, 0.0] if "solar" in text else [0.0, 1.0] for text in texts]

        path = self.path / "chroma"
        self.assertEqual(dense_retrieve((first, second), "lunar", path, 1, embed, "unit"), [second])
        cache_hit = Mock(side_effect=embed)
        self.assertEqual(dense_retrieve((first,), "lunar", path, 2, cache_hit, "unit"), [first])
        cache_hit.assert_called_once_with(["lunar"])

    def test_delete_pdf_cleans_all_model_indexes_and_keeps_other_papers(self):
        """真实临时 Chroma 覆盖旧 ID、多个模型、重复删除及其他论文缓存。"""
        import chromadb
        from chromadb.config import Settings
        documents = PaperDocuments(self.path / "uploads")
        parsed = documents.save(sample_pdf(), "example.pdf")
        first = parsed.chunks[0]
        second = replace(first, paper_id="other", chunk_id="other-1")
        path = self.path / "chroma"
        embed = lambda texts: [[1.0, 0.0] for _ in texts]
        for namespace in ("old", "new"):
            dense_retrieve((first, second), "query", path, 2, embed, namespace)
        client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        collections = [client.get_collection(c.name, embedding_function=None) for c in client.list_collections()]
        for collection in collections:
            collection.upsert(ids=["older:" + first.chunk_id], embeddings=[[1.0, 0.0]],
                              metadatas=[{"paper_revision": "older"}])
        with self.assertRaises(ValueError):
            documents.delete("../other")
        documents.delete(parsed.paper_id)
        documents.delete(parsed.paper_id)
        self.assertFalse((documents.root / f"{parsed.paper_id}.pdf").exists())
        self.assertEqual(len(collections), 2)
        for collection in collections:
            self.assertEqual([m["paper_id"] for m in collection.get()["metadatas"]], ["other"])

    def test_hybrid_fuses_two_lists_and_excludes_references(self):
        """验证两路检索如何融合并排除参考文献。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        first = PaperChunk("p1", "c1", "Results", "experiments", 1, 1, "text", "solar panel")
        second = replace(first, paper_id="p2", chunk_id="c2", content="photovoltaic response")
        reference = replace(first, chunk_id="ref", kind="references")
        dense = Mock(return_value=[second, first])
        rerank = Mock(side_effect=lambda _query, rows: list(reversed(rows)))
        result = hybrid_retrieve((first, second, reference), "solar", self.path, dense, rerank)
        self.assertEqual(result.chunks, (second, first))
        self.assertNotIn(reference, dense.call_args.args[0])
        self.assertEqual(result.notices, ())

    def test_two_approvals_and_restart_from_sqlite(self):
        """验证 SQLite 连接重新打开后仍可独立完成两次人工审批。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        papers = [_paper(1), _paper(2)]
        search = Mock(return_value=SearchResult(papers=papers, issues=[], succeeded=1))
        db = str(self.path / "checkpoint.sqlite3")
        documents = PaperDocuments(self.path / "uploads")
        config = {"configurable": {"thread_id": "task-1"}}
        with SqliteSaver.from_conn_string(db) as saver:
            graph = build_graph(saver, documents, search, _plan)
            result = graph.invoke({"topic": "compare solar", "mode": "compare", "attachments": []}, config)
            proposal = result["__interrupt__"][0]
            self.assertEqual(proposal.value["step"], "plan")
            search.assert_not_called()
        with SqliteSaver.from_conn_string(db) as saver, patch.object(constants, "WORKFLOW_MAX_SUPPLEMENTAL_ROUNDS", 0):
            graph = build_graph(saver, documents, search, _plan)
            restored = graph.get_state(config)
            self.assertEqual(restored.interrupts[0].id, proposal.id)
            graph.invoke(Command(resume={proposal.id: {"approved": True, "plan": proposal.value["plan"]}}), config)
            approval = graph.get_state(config).interrupts[0]
            self.assertEqual(approval.value["step"], "papers")
            self.assertEqual(search.call_count, 2)
            final = graph.invoke(Command(resume={approval.id: {
                "approved": True, "ids": [p.paper_id for p in papers], "outline": "Approved outline",
            }}), config)
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["outline"], "Approved outline")
        self.assertEqual(len(final["evidence"]), 2)
        self.assertTrue(final["evidence_notes"])

    def test_reflection_is_bounded_and_avoids_duplicate_queries(self):
        """验证补检索受到轮数限制且不重复查询。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        search = Mock(return_value=SearchResult(papers=[], issues=[], succeeded=1))
        config = {"configurable": {"thread_id": "empty"}}
        with SqliteSaver.from_conn_string(":memory:") as saver:
            graph = build_graph(saver, PaperDocuments(self.path), search, _plan)
            initial = graph.invoke({"topic": "solar", "mode": "search"}, config)
            proposal = initial["__interrupt__"][0]
            final = graph.invoke(Command(resume={proposal.id: {"approved": True, "plan": proposal.value["plan"]}}),
                                 config)
        queried = [call.args[0].queries[0] for call in search.call_args_list]
        self.assertEqual(final["status"], "completed")
        self.assertGreater(final["round"], 0)
        self.assertLessEqual(final["round"], constants.WORKFLOW_MAX_SUPPLEMENTAL_ROUNDS)
        self.assertEqual(len(queried), len(set(queried)))
        self.assertTrue(final["search_notes"])

    def test_search_node_retries_a_transient_failure(self):
        """首个网络故障由查询节点重试，其他查询的成功结果仍在 checkpoint 内。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """
        success = SearchResult(papers=[_paper(1)], issues=[], succeeded=1)
        search = Mock(side_effect=[httpx.ConnectError("temporary"), success, success])
        config = {"configurable": {"thread_id": "retry"}}
        with SqliteSaver.from_conn_string(":memory:") as saver, patch.object(
            constants, "WORKFLOW_MAX_SUPPLEMENTAL_ROUNDS", 0,
        ):
            graph = build_graph(saver, PaperDocuments(self.path), search, _plan)
            proposal = graph.invoke({"topic": "solar", "mode": "search"}, config)["__interrupt__"][0]
            final = graph.invoke(Command(resume={proposal.id: {"approved": True, "plan": proposal.value["plan"]}}),
                                 config)
        self.assertEqual(search.call_count, 3)
        self.assertEqual(len(final["query_results"]), 2)
        self.assertEqual(final["status"], "completed")

    def test_f02_agent_approves_scope_and_supplements_on_missing_evidence(self):
        """验证 F02 审批前不读文档、补证不越出批准范围。

        参数
            无显式参数。

        返回
            None。执行断言，偏离预期时由测试框架报告。
        """

        documents = PaperDocuments(self.path / "uploads")
        parsed = documents.save(sample_pdf(), "paper.pdf")
        item = describe_upload(parsed)
        chunk = next(c for c in parsed.chunks if "21 percent" in c.content)
        grounded = ReadingResult((EvidenceClaim("answer", "21 percent", "21 percent", chunk),))
        config = {"configurable": {"thread_id": "f02"}}
        question = "What was the benchmark efficiency?"
        search = Mock()
        with SqliteSaver.from_conn_string(":memory:") as saver, patch(
            "backend.agent.nodes.document_task.answer_paper",
            side_effect=[ReadingResult(()), grounded],
        ) as answer:
            graph = build_graph(saver, documents, search=search)
            initial = graph.invoke({"feature": "f02", "action": "answer", "topic": question,
                                    "attachments": [item]}, config)
            pending = initial["__interrupt__"][0]
            self.assertEqual(pending.value["titles"], [parsed.title])
            answer.assert_not_called()
            final = graph.invoke(Command(resume={pending.id: {"approved": True}}), config)
        self.assertEqual([call.kwargs["supplement"] for call in answer.call_args_list], [False, True])
        self.assertTrue(all(call.args[0].paper_id == parsed.paper_id for call in answer.call_args_list))
        self.assertEqual(final["document_round"], 1)
        self.assertEqual(final["reading"]["claims"][0]["chunk"]["page_start"], 2)
        self.assertEqual(final["status"], "completed")
        search.assert_not_called()
