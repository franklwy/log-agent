"""离线索引器：将日志模板向量化后存入 ChromaDB。"""

import chromadb
from openai import OpenAI

import config
from indexer.log_parser import discover_log_files, extract_templates
from utils.console import console


def _get_embeddings(texts: list[str]) -> list[list[float]]:
    """批量获取 embedding 向量。"""
    client = OpenAI(
        api_key=config.EMBEDDING_API_KEY,
        base_url=config.EMBEDDING_BASE_URL,
    )
    resp = client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=texts,
        dimensions=config.EMBEDDING_DIMENSIONS,
        encoding_format="float",
    )
    return [d.embedding for d in resp.data]


def build_index(log_dir: str, batch_size: int = 32) -> None:
    """
    离线索引入口：解析日志 → 提取模板 → 向量化 → 写入 ChromaDB。

    Args:
        log_dir: 日志根目录
        batch_size: 每批 embedding 请求的模板数
    """
    console.print(f"[bold]开始索引目录: {log_dir}[/bold]")

    files = discover_log_files(log_dir)
    console.print(f"发现 {len(files)} 个日志文件")
    if not files:
        return

    db = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = db.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    batch_docs: list[str] = []
    batch_metas: list[dict] = []
    batch_ids: list[str] = []
    total = 0

    for tpl, meta in extract_templates(files):
        batch_docs.append(tpl)
        batch_metas.append(meta)
        batch_ids.append(f"tpl_{total}")
        total += 1

        if len(batch_docs) >= batch_size:
            _flush_batch(collection, batch_docs, batch_metas, batch_ids)
            batch_docs, batch_metas, batch_ids = [], [], []

    # 处理剩余
    if batch_docs:
        _flush_batch(collection, batch_docs, batch_metas, batch_ids)

    console.print(f"[bold green]索引完成，共写入 {total} 条模板[/bold green]")


def _flush_batch(
    collection: chromadb.Collection,
    docs: list[str],
    metas: list[dict],
    ids: list[str],
) -> None:
    """将一批模板向量化并写入 ChromaDB。"""
    embeddings = _get_embeddings(docs)
    collection.upsert(
        ids=ids,
        documents=docs,
        embeddings=embeddings,
        metadatas=metas,
    )
    console.print(f"  已写入 {len(docs)} 条模板")
