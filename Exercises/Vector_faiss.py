"""Vectors -> Vector database (FAISS, local index saved to disk).

Install:  pip install faiss-cpu sentence-transformers numpy
Uses chunk_text / embed_chunks from chunk_to_embedding.py (same folder).

FAISS stores only vectors, so chunk text + metadata are kept in a JSON
file next to the index (row i in the index == entry i in the JSON).
"""
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_FILE = "faiss.index"
META_FILE = "faiss_meta.json"


def build_index(vectors: np.ndarray) -> faiss.Index:
    """Flat inner-product index. With normalized vectors, IP == cosine similarity."""
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save(index, chunks, source, folder="./faiss_db"):
    os.makedirs(folder, exist_ok=True)
    faiss.write_index(index, os.path.join(folder, INDEX_FILE))
    meta = [{"text": c, "source": source, "chunk_index": i} for i, c in enumerate(chunks)]
    with open(os.path.join(folder, META_FILE), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


def load(folder="./faiss_db"):
    index = faiss.read_index(os.path.join(folder, INDEX_FILE))
    with open(os.path.join(folder, META_FILE), encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta


def query_db(index, meta, question, top_k=3):
    """Embed the question and return the nearest chunks with similarity scores."""
    model = SentenceTransformer(MODEL_NAME)
    q = model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, top_k)
    return [
        (meta[i]["text"], float(s), meta[i])
        for s, i in zip(scores[0], ids[0])
        if i != -1  # -1 = no result (index smaller than top_k)
    ]

