"""本地 BGE-M3 语义向量及按论文范围查询的持久化 Chroma。

模块职责
    用本地 BGE 编码问题或片段，通过 Chroma 持久化并在选中的论文版本内召回。
"""

from collections.abc import Callable
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import sys
from threading import Lock

from backend.core import constants
from backend.ingestion.chunker import PaperChunk

BGE_EMBEDDER_REPO = "BAAI/bge-m3"
BGE_RERANKER_REPO = "BAAI/bge-reranker-v2-m3"
_INDEX_LOCK = Lock()
_EMBED_LOCK = Lock()


def model_directory(model_repo: str) -> Path:
    """指定环境或配置目录中的本地模型路径。
    """
    root = Path(os.getenv("RESEARCHPILOT_MODELS_DIR") or Path(sys.prefix) / "models")
    return root / model_repo.rsplit("/", 1)[-1]


def model_ready(path: Path) -> bool:
    """确认配置和权重文件都已到位，配置与一种支持的权重文件都存在时为返回True。
    """
    return (path / "config.json").is_file() and any(
        (path / filename).is_file() for filename in ("pytorch_model.bin", "model.safetensors")
    )


@lru_cache(maxsize=1)
def _encoder(path: Path):
    """按需加载 BGE，避免学术检索和 PDF 阅读启动时加载权重。
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(path), device="cpu", local_files_only=True)


def embed_bge(texts: list[str]) -> list[list[float]]:
    """用 BGE-M3 生成归一化稠密向量，缺少权重时允许上层降级。
    """
    path = model_directory(BGE_EMBEDDER_REPO)
    if not model_ready(path):
        raise FileNotFoundError("本地 BGE-M3 权重不存在")
    with _EMBED_LOCK:
        vectors = _encoder(path).encode(texts, normalize_embeddings=True,
                                        batch_size=constants.EMBEDDING_BATCH_SIZE)
    return vectors.tolist()


@lru_cache(maxsize=4)
def _collection(path: Path, name: str):
    """存储由调用方提供的向量，关闭 Chroma 默认模型下载。
    返回使用外部向量的持久化集合句柄。
    """
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(name=name, 
                                           embedding_function=None,
                                           configuration={"hnsw": {"space": "cosine"}})


def delete_paper_index(path: Path, paper_id: str) -> None:
    """清除指定语料在本应用各模型集合中的全部版本，空库或重复删除均安全。"""
    if not paper_id or not (path / "chroma.sqlite3").is_file():
        return
    import chromadb
    from chromadb.config import Settings
    import re

    # 历史条目只保存版本哈希。其 ID 的冒号后为原解析器生成的片段 ID。
    legacy = (re.escape(paper_id[:16]) + r"-\d+" if re.fullmatch(r"[0-9a-f]{64}", paper_id)
              else re.escape(paper_id) + r":\d+")
    with _INDEX_LOCK:
        client = chromadb.PersistentClient(path=str(path.resolve()), settings=Settings(anonymized_telemetry=False))
        for info in client.list_collections():
            if not re.fullmatch(r"researchpilot-[0-9a-f]{24}", info.name):
                continue
            collection = client.get_collection(info.name, embedding_function=None)
            collection.delete(where={"paper_id": paper_id})
            offset = 0
            while True:
                batch = collection.get(offset=offset, limit=constants.EMBEDDING_BATCH_SIZE, include=["metadatas"])
                if not batch["ids"]:
                    break
                stale = [key for key, meta in zip(batch["ids"], batch["metadatas"])
                         if meta and "paper_revision" in meta and "paper_id" not in meta
                         and re.fullmatch(legacy, key.partition(":")[2])]
                if stale:
                    collection.delete(ids=stale)
                # 已删除的行不占下一页的偏移。
                offset += len(batch["ids"]) - len(stale)


def dense_retrieve(
    chunks: tuple[PaperChunk, ...], 
    query: str, 
    path: Path, 
    limit: int,
    embed: Callable = embed_bge, 
    namespace: str | None = None,
) -> list[PaperChunk]:
    """在允许召回的片段中对query进行召回
    参数
        chunks：本次允许索引和召回的证据片段。
        query：要编码的用户问题。
        path：Chroma 本地库目录。
        limit：稠密召回上限。
        embed：可替换的向量编码函数。
        namespace：可选索引模型命名空间。
    """
    if not chunks or not limit:
        return []
    model = model_directory(BGE_EMBEDDER_REPO)
    if embed is embed_bge and not model_ready(model):
        raise FileNotFoundError("本地 BGE-M3 权重不存在")
    by_paper = {}  
    
    # 确定这次可以检索哪些片段。 
    # 代码按 paper_id 分组，同一篇论文内按 chunk_id 去重。
    # 随后用每组片段计算一个 revision_id。
    # 论文重新切分后，这个标识会变化，因此查询可以避开旧版片段。
    for chunk in chunks:
        by_paper.setdefault(chunk.paper_id, {})[chunk.chunk_id] = chunk
    metadata, by_key, revisions = {}, {}, []
    for group in by_paper.values():
        #给缺少索引的片段计算向量。
        revision = sha256()
        for chunk in group.values():
            revision.update(repr(chunk).encode("utf-8"))
        revision_id = revision.hexdigest()
        revisions.append(revision_id)
        for chunk in group.values():
            key = f"{revision_id}:{chunk.chunk_id}"
            by_key[key] = chunk
            # [2026-12-10 · 2026-12-10-1345-paper-index] 保留旧元数据格式供兼容核对。
            # metadata[key] = {"paper_revision": revision_id}
            metadata[key] = {"paper_revision": revision_id, "paper_id": chunk.paper_id}
    files = (model / "pytorch_model.bin", model / "model.safetensors", model / "config.json")
    identity = (namespace or str(model.resolve())) + repr([
        (file.name, file.stat().st_mtime_ns) for file in files if file.is_file()
    ])
    collection_name = "researchpilot-" + sha256(identity.encode("utf-8")).hexdigest()[:24]
        
        # 未写入本地chroma的片段，把“章节名 + 正文”交给 embed() 编码并写入。
        # 版本标识取决于这篇论文的整组片段。重新切分后，查询会使用新的版本标识。 
    with _INDEX_LOCK:
        collection = _collection(path.resolve(), collection_name)
        keys = list(by_key)
        for offset in range(0, len(keys), constants.EMBEDDING_BATCH_SIZE):
            ids = keys[offset:offset + constants.EMBEDDING_BATCH_SIZE]
            existing = set(collection.get(ids=ids, include=[])["ids"])
            # 若本批片段都已写入索引，missing 为空，直接复用已有向量。
            missing = [key for key in ids if key not in existing]
            if missing:
                texts = [f"{by_key[key].section}\n{by_key[key].content}" for key in missing]
                collection.upsert(ids=missing, embeddings=embed(texts),
                                  metadatas=[metadata[key] for key in missing])
        
        # 用当前问题查向量库，并返回查询结果
        query_vector = embed([query])
        # 同一索引可存多篇论文，查询时按本次传入的论文版本过滤。
        result = collection.query(query_embeddings=query_vector, n_results=min(limit, len(by_key)),
                                  where={"paper_revision": {"$in": revisions}}, include=[])
    return [by_key[key] for key in result["ids"][0] if key in by_key]
