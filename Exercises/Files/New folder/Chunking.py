"""
Generic text chunking toolkit for RAG.

Methods: fixed, recursive, sentence, paragraph, semantic, heading, qa, table
Usage:
    from chunking_generic import chunk
    chunks = chunk(text, method="recursive", chunk_size=500, overlap=50)

Optional packages (only for some methods):
    scikit-learn (semantic, TF-IDF), sentence-transformers (semantic, embeddings),
    langchain-text-splitters (recursive_langchain)
"""
import re
from typing import Callable, Dict, List, Optional, Sequence

    # ---------------------------------------------------------------------------
    # Fixed-size (characters or tokens, with overlap)
    # ---------------------------------------------------------------------------
def fixed_size(text: str, chunk_size: int = 500, overlap: int = 50,
            tokenizer: Optional[Callable[[str], List[str]]] = None) -> List[str]:
    """Split into windows of `chunk_size` characters (default) or tokens.
    Pass e.g. tokenizer=str.split to chunk by words; any callable returning a
    list of tokens works (e.g. a HuggingFace/tiktoken wrapper)."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("need chunk_size > 0 and 0 <= overlap < chunk_size")
    step = chunk_size - overlap
    units = tokenizer(text) if tokenizer else text
    joiner = " " if tokenizer else ""
    chunks = []
    for i in range(0, len(units), step):
        chunks.append(joiner.join(units[i:i + chunk_size]))
        if i + chunk_size >= len(units):
            break
    return chunks


# ---------------------------------------------------------------------------
# Recursive (biggest separator first, fall back to smaller ones)
# ---------------------------------------------------------------------------
def recursive(text: str, chunk_size: int = 500,
            separators: Sequence[str] = ("\n\n", "\n", ". ", " ", "")) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep) if sep else list(text)
    chunks, current = [], ""
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > chunk_size and rest:          # too big -> split deeper
            if current.strip():
                chunks.append(current.strip())
                current = ""
            chunks.extend(recursive(piece, chunk_size, rest))
        elif len(current) + len(piece) <= chunk_size:  # fits -> merge
            current += piece
        else:                                          # start a new chunk
            if current.strip():
                chunks.append(current.strip())
            current = piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def recursive_langchain(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap).split_text(text)


# ---------------------------------------------------------------------------
# Sentence-based
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def sentence(text: str, sentences_per_chunk: int = 5, overlap: int = 1) -> List[str]:
    sents = split_sentences(text)
    step = max(1, sentences_per_chunk - overlap)
    chunks = []
    for i in range(0, len(sents), step):
        chunks.append(" ".join(sents[i:i + sentences_per_chunk]))
        if i + sentences_per_chunk >= len(sents):
            break
    return chunks


# ---------------------------------------------------------------------------
# Paragraph-based
# ---------------------------------------------------------------------------
def paragraph(text: str, min_chars: int = 0) -> List[str]:
    """One chunk per paragraph; paragraphs shorter than `min_chars` are merged
    into the following one."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        buf = f"{buf}\n\n{p}" if buf else p
        if len(buf) >= min_chars:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


# ---------------------------------------------------------------------------
# Semantic (new chunk when adjacent sentences stop being similar)
# ---------------------------------------------------------------------------
def semantic(text: str, threshold: float = 0.1, backend: str = "tfidf",
            model_name: str = "all-MiniLM-L6-v2") -> List[str]:
    """backend='tfidf' (scikit-learn, no download; use threshold ~0.05-0.2) or
    backend='transformers' (sentence-transformers; use threshold ~0.4-0.6)."""
    sents = split_sentences(text)
    if len(sents) < 2:
        return sents
    if backend == "transformers":
        import numpy as np
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer(model_name).encode(sents, normalize_embeddings=True)
        sims = [float(np.dot(emb[i], emb[i + 1])) for i in range(len(sents) - 1)]
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        m = TfidfVectorizer(stop_words="english").fit_transform(sents)
        sims = [float(cosine_similarity(m[i], m[i + 1])[0][0]) for i in range(len(sents) - 1)]
    chunks, current = [], [sents[0]]
    for s, sim in zip(sents[1:], sims):
        if sim < threshold:
            chunks.append(" ".join(current))
            current = []
        current.append(s)
    chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# Structure-based: markdown headings, and generic marker-based (Q/A, etc.)
# ---------------------------------------------------------------------------
def heading(text: str, doc_title: str = "", keep_path: bool = True) -> List[str]:
    """Chunk by markdown headings (#, ##, ...). Each chunk is prefixed with its
    heading path (e.g. 'Doc > Section > Subsection') so context travels along."""
    chunks, path, body = [], [], []

    def flush():
        content = "\n".join(body).strip()
        if content:
            prefix = " > ".join(([doc_title] if doc_title else []) + path)
            chunks.append(f"{prefix}\n{content}" if keep_path and prefix else content)

    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            body = []
            level = len(m.group(1))
            path = path[:level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    flush()
    return chunks


def marker(text: str, pattern: str = r"^Q:") -> List[str]:
    """Start a new chunk at every line matching `pattern` (default: FAQ 'Q:')."""
    parts = re.split(rf"(?m)(?={pattern})", text)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Table-based: each row becomes one self-describing sentence
# ---------------------------------------------------------------------------
def table(rows: List[Dict[str, object]], row_sep: str = ". ") -> List[str]:
    """rows: list of dicts (csv.DictReader, df.to_dict('records'), ...).
    Output example: 'ColA: x. ColB: y. ColC: z.'"""
    return [row_sep.join(f"{k}: {v}" for k, v in row.items()) + "." for row in rows]


# ---------------------------------------------------------------------------
# Single entry point
# ---------------------------------------------------------------------------
METHODS: Dict[str, Callable[..., List[str]]] = {
    "fixed": fixed_size,
    "recursive": recursive,
    "recursive_langchain": recursive_langchain,
    "sentence": sentence,
    "paragraph": paragraph,
    "semantic": semantic,
    "heading": heading,
    "marker": marker,
    "table": table,
}


def chunk(data, method: str = "recursive", **kwargs) -> List[str]:
    if method not in METHODS:
        raise ValueError(f"unknown method '{method}'. Choose from: {list(METHODS)}")
    return METHODS[method](data, **kwargs)

