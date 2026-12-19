"""Vectors -> Vector database (ChromaDB, local and persistent).

Install:  pip install chromadb sentence-transformers numpy
Uses chunk_text / embed_chunks from chunk_to_embedding.py (same folder).
"""
import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


def store_vectors(chunks, vectors, source="doc1", path="./chroma_db",
                  collection_name="docs"):
    """Insert chunks + their embeddings (+ metadata) into a Chroma collection."""
    client = chromadb.PersistentClient(path=path)
    # cosine distance matches our normalized embeddings
    col = client.get_or_create_collection(
        name=collection_name, metadata={"hnsw:space": "cosine"}
    )
    col.upsert(  # upsert = safe to re-run; same ids get overwritten
        ids=[f"{source}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vectors.tolist(),
        metadatas=[{"source": source, "chunk_index": i} for i in range(len(chunks))],
    )
    return col


def query_db(col, question, top_k=3, source=None):
    """Embed the question and fetch the nearest chunks, optionally filtered."""
    model = SentenceTransformer(MODEL_NAME)
    q_vec = model.encode([question], normalize_embeddings=True).tolist()
    res = col.query(
        query_embeddings=q_vec,
        n_results=top_k,
        where={"source": source} if source else None,
    )
    return [
        (doc, 1 - dist, meta)  # similarity = 1 - cosine distance
        for doc, dist, meta in zip(
            res["documents"][0], res["distances"][0], res["metadatas"][0]
        )
    ]