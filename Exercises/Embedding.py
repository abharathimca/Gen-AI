"""Chunk -> Embedding: split text into chunks, then convert each chunk
into a numerical vector that captures its semantic meaning.

Install:  pip install sentence-transformers numpy
"""
import numpy as np
from importlib import import_module

try:
    SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
except ModuleNotFoundError:
    SentenceTransformer = None


_MODELS = {}


def _get_model(model_name):
    if SentenceTransformer is None:
        raise ImportError("Install sentence-transformers with: pip install sentence-transformers")
    if model_name not in _MODELS:           # load once, reuse for every file
        _MODELS[model_name] = SentenceTransformer(model_name)
    return _MODELS[model_name]


def embed_chunks(chunks: list[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Convert each chunk into a dense vector (384-dim for MiniLM)."""
    model = _get_model(model_name)
    # normalize so cosine similarity == dot product
    return model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)

def search(query: str, chunks: list[str], embeddings: np.ndarray,
           model_name: str = "all-MiniLM-L6-v2", top_k: int = 3):
    """Embed the query and return the most semantically similar chunks."""
    model = _get_model(model_name)
    q = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ q
    best = np.argsort(scores)[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in best]