"""显式准备 BGE-M3 和 BGE 重排模型，工作台运行时仅从本地读取。

模块职责
    准备本地 BGE 权重的命令行入口，按限定仓库和文件加载模型资源。
"""

from concurrent.futures import ThreadPoolExecutor
import os

from backend.core.config import load_config
from backend.retrieval.vector_store import BGE_EMBEDDER_REPO, BGE_RERANKER_REPO, model_directory

_MODEL_FILES = {
    BGE_EMBEDDER_REPO: ("*.json", "1_Pooling/config.json", "sentencepiece.bpe.model", "pytorch_model.bin"),
    BGE_RERANKER_REPO: ("*.json", "sentencepiece.bpe.model", "model.safetensors"),
}


def _download(repo: str) -> str:
    """仅下载本项目需要的模型文件到 D 盘环境模型目录。
        repo：受支持的 Hugging Face 模型仓库 ID。
    返回
        本地权重目录。调用会联网下载或复用已有权重。
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, allow_patterns=_MODEL_FILES[repo],
                             local_dir=model_directory(repo))


def main() -> None:
    """同时准备两份权重，将 Hugging Face 的临时缓存留在模型根目录。
    参数
        无显式参数。
    返回
        None。准备模型目录、下载 BGE 权重并输出保存位置。
    """
    load_config()
    root = model_directory(BGE_EMBEDDER_REPO).parent
    os.environ.setdefault("HF_HOME", str(root / ".huggingface"))
    with ThreadPoolExecutor(max_workers=len(_MODEL_FILES)) as pool:
        for location in pool.map(_download, _MODEL_FILES):
            print(location, flush=True)

if __name__ == "__main__":
    main()
