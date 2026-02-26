"""语义模板检索：从 ChromaDB 中查询最相似的日志模板。"""

import chromadb
from openai import OpenAI

import config


def _get_embedding(text: str) -> list[float]:
    """调用阿里云百炼 text-embedding-v4 获取向量。"""
    client = OpenAI(
        api_key=config.EMBEDDING_API_KEY,
        base_url=config.EMBEDDING_BASE_URL,
    )
    resp = client.embeddings.create(
        model=config.EMBEDDING_MODEL,
        input=text,
        dimensions=config.EMBEDDING_DIMENSIONS,
        encoding_format="float",
    )
    return resp.data[0].embedding


def _get_collection() -> chromadb.Collection:
    """获取 ChromaDB 集合句柄。"""
    db = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return db.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def query_semantic_templates(
    query: str,
    top_k: int = 5,
) -> str:
    """
    语义检索日志模板。

    Args:
        query: 自然语言查询或日志片段
        top_k: 返回最相似的模板数量

    Returns:
        格式化的检索结果文本
    """
    embedding = _get_embedding(query)
    collection = _get_collection()

    if collection.count() == 0:
        return "ChromaDB 为空，请先运行离线索引 (python main.py index <日志目录>)。"

    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(top_k, collection.count()),
    )

    lines = []
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    )):
        source = meta.get("source", "未知")
        count = meta.get("count", "?")
        first = meta.get("first_seen", "")
        last = meta.get("last_seen", "")
        levels = meta.get("level_dist", "")

        lines.append(f"[{i+1}] 相似度={1-dist:.3f}  出现次数={count}")
        lines.append(f"    模板: {doc}")
        lines.append(f"    来源: {source}")
        if first or last:
            lines.append(f"    时间: {first} ~ {last}")
        if levels:
            lines.append(f"    级别分布: {levels}")
    return "\n".join(lines) if lines else "未检索到相关模板。"
