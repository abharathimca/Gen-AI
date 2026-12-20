"""
smart_chunk: analyse already-cleaned text, pick the best method from
chunking_generic.py, and return the chunks.

    from smart_chunk import smart_chunk
    chunks, method = smart_chunk(clean_text)
"""
import re
from typing import List, Tuple

from Chunking import chunk, recursive

CHUNK_SIZE = 800   # max characters per chunk (bigger ones are re-split)
MIN_CHARS = 150    # smaller chunks are merged into the next one

NUMBERED = r"^\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}$"    # e.g. "3.1 Fixed-Size Chunking"
QUESTION = r"^\s*(?i:Q\d*[:.)]|Question\s*\d*[:.])"
QUESTION_NUM = r"^\s*(?i:Question|Q)\s*\d+\s*[:.)]"   # numbered only: "QUESTION 3:", "Q2."
ANSWER = r"^\s*(?i:A\d*[:.)]|Answer\s*\d*[:.])"

def _count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, flags=re.M))


def analyse(text: str) -> Tuple[str, dict, str]:
    """Return (method, kwargs, reason) for this text."""
    if len(text) <= CHUNK_SIZE:
        return "recursive", {"chunk_size": CHUNK_SIZE}, "short text"

    q, a = _count(QUESTION, text), _count(ANSWER, text)
    if q >= 3 and a >= 3 and abs(q - a) <= max(1, q // 4):
        return "marker", {"pattern": QUESTION}, "Q/A pairs"
    if _count(QUESTION_NUM, text) >= 3 and a == 0:      # numbered exercise lists without answers
        return "marker", {"pattern": QUESTION_NUM}, "question list"

    if _count(r"^#{1,6}\s+\S", text) >= 2:
        return "heading", {}, "markdown headings"

    if _count(NUMBERED, text) >= 3:
        return "marker", {"pattern": r"^\d+(?:\.\d+)*\.?\s+[A-Z]"}, "numbered section headings"

    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) >= 4:
        avg = sum(len(p) for p in paras) / len(paras)
        if 80 <= avg <= CHUNK_SIZE:
            return "paragraph", {"min_chars": 200}, "well-formed paragraphs"

    return "recursive", {"chunk_size": CHUNK_SIZE}, "no clear structure"


def smart_chunk(text: str, verbose: bool = True) -> Tuple[List[str], str]:
    method, kwargs, reason = analyse(text)
    chunks = chunk(text, method=method, **kwargs)

    # re-split oversized chunks, then merge tiny ones
    sized = []
    for c in chunks:
        sized.extend(recursive(c, CHUNK_SIZE) if len(c) > CHUNK_SIZE * 1.5 else [c])
    merged = []
    for c in sized:
        if merged and len(merged[-1]) < MIN_CHARS:
            merged[-1] += "\n" + c
        else:
            merged.append(c)

    if verbose:
        print(f"method={method} ({reason}) -> {len(merged)} chunks")
    return merged, method

