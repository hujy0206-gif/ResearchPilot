"""用本地 BGE 交叉编码器重排同一问题的候选证据。

模块职责
    加载本地交叉编码器，对问题与候选证据联合评分。
"""

from functools import lru_cache
from pathlib import Path
from threading import Lock

from backend.core import constants
from backend.ingestion.chunker import PaperChunk
from backend.retrieval.vector_store import BGE_RERANKER_REPO, model_directory, model_ready

_LOCK = Lock()


@lru_cache(maxsize=1)
def _encoder(path: Path):
    """加载本地多语言重排模型，以固定 token 预算运行。
    """
    from sentence_transformers import CrossEncoder
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # GPU 直接加载半精度权重，给 4 GB 显卡留出配对推理空间。CPU 沿用模型默认精度。
    return CrossEncoder(str(path), 
                        device=device, 
                        local_files_only=True,
                        max_length=constants.RERANK_MAX_TOKENS,
                        model_kwargs={"torch_dtype": torch.float16} if device == "cuda" else {})

def rerank_bge(query: str, chunks: list[PaperChunk]) -> list[PaperChunk]:
    """按query对召回的chunks进行重排
    """
    if not chunks:
        return []
    path = model_directory(BGE_RERANKER_REPO)
    if not model_ready(path):
        raise FileNotFoundError("本地 BGE 重排权重不存在")
    pairs = [(query, f"{chunk.section}\n{chunk.content}") for chunk in chunks]
    with _LOCK:
        scores = _encoder(path).predict(pairs, batch_size=constants.RERANK_BATCH_SIZE)
    return [chunk for _, chunk in sorted(zip(scores, chunks), key=lambda item: -item[0])]
