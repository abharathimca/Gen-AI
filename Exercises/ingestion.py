# Document ingestion: file -> clean text -> chunks -> embeddings -> FAISS
import sys
from pathlib import Path

from Chunk_AI import smart_chunk
from DocumentPreprocessor import DocumentPreprocessor
from Embedding import embed_chunks
from Vector_faiss import FaissStore

FILES_DIR = Path(__file__).resolve().parent / "Files"
DB_FOLDER = Path(__file__).resolve().parent / "faiss_db"
TESSERACT_WINDOWS = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def load_and_chunk(path: Path):
    """Return (chunks, method) for one file, or None if the type is unsupported."""
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        from Py_txt_md_Preprocessing import read_text_file
        return smart_chunk(read_text_file(path))
    if ext == ".py":
        from Py_txt_md_Preprocessing import chunk_python, read_python_file
        return chunk_python(read_python_file(path), path.name)   # structure-aware: one chunk per function/class
    if ext == ".pdf":
        text = DocumentPreprocessor(header_margin=50, footer_margin=50).extract_and_clean(str(path))
        return smart_chunk(text)
    if ext in (".jpg", ".jpeg", ".png"):
        import pytesseract
        if TESSERACT_WINDOWS.exists():                            # only needed on Windows
            pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_WINDOWS)
        from Image_Preprocessing import ocr, preprocess
        return smart_chunk(ocr(preprocess(str(path))))
    return None   # .csv/.xlsx and anything else: not handled yet


def main():
    db = None
    for path in sorted(FILES_DIR.glob("*.*")):
        print(path.name)
        result = load_and_chunk(path)
        if result is None:
            print(f"  skipped (unsupported type: {path.suffix})")
            continue                                   # was `break`: that stopped ALL remaining files
        chunks, method = result
        if not chunks:
            print("  skipped (no text found)")
            continue

        vectors = embed_chunks(chunks)
        if db is None:                                 # open once; dim comes from the vectors
            db = FaissStore(dim=vectors.shape[1], folder=str(DB_FOLDER))
        removed = db.delete_by_source(path.name)       # re-running replaces the old copy, no duplicates
        metadata = [{"source": path.name, "chunk_index": i, "method": method}
                    for i in range(len(chunks))]
        ids = db.add(vectors, chunks, metadata)
        db.save()
        print(f"  {len(chunks)} chunks ({method}); replaced {removed} old; total records = {db.count()}")


if __name__ == "__main__":
    sys.exit(main())
