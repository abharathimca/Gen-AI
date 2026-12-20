"""CRUD on a local FAISS vector database. Vectors and chunks are already prepared.

Install:  pip install faiss-cpu numpy

Each record has a stable integer id. FAISS holds the vectors; a JSON file next to
the index holds {id: {"text": ..., **metadata}}. Both are saved together.
"""
import json
import os

import faiss
import numpy as np

INDEX_FILE = "faiss.index"
META_FILE = "faiss_meta.json"


def _prep(vectors):
    """float32, 2-D, L2-normalized (so inner product == cosine similarity)."""
    v = np.ascontiguousarray(np.atleast_2d(vectors), dtype="float32")
    faiss.normalize_L2(v)
    return v


class FaissStore:
    def __init__(self, dim=None, folder="./faiss_db"):
        self.folder = folder
        self.index_path = os.path.join(folder, INDEX_FILE)
        self.meta_path = os.path.join(folder, META_FILE)
        if os.path.exists(self.index_path):          # open existing DB
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, encoding="utf-8") as f:
                saved = json.load(f)
            if not isinstance(saved, dict) or not isinstance(self.index, faiss.IndexIDMap2):
                raise ValueError(
                    f"{folder} was created by Vector_faiss.py (older format). "
                    "Use a different folder, e.g. FaissStore(dim=384, folder='./faiss_crud_db'), "
                    "or delete this folder and rebuild.")
            self.meta = {int(k): v for k, v in saved["meta"].items()}
            self.next_id = saved["next_id"]
        else:                                          # create new DB
            if dim is None:
                raise ValueError("dim is required when creating a new DB")
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
            self.meta = {}
            self.next_id = 0

    # ---------- CREATE ----------
    def add(self, vectors, chunks, metadata):
        """Add vectors + their chunk texts. Returns the list of new ids."""
        v = _prep(vectors)
        if len(v) != len(chunks):
            raise ValueError(f"vectors ({len(v)}) and chunks ({len(chunks)}) must have the same length")
        # metadata: None, one dict (applied to every chunk), or a list with one dict per chunk
        if metadata is None:
            metadata = [{}] * len(chunks)
        elif isinstance(metadata, dict):
            metadata = [metadata] * len(chunks)
        elif len(metadata) != len(chunks):
            raise ValueError(f"metadata has {len(metadata)} items but there are {len(chunks)} chunks; "
                             "pass one dict for all chunks or one dict per chunk")
        ids = list(range(self.next_id, self.next_id + len(v)))
        self.index.add_with_ids(v, np.array(ids, dtype="int64"))   # only after all checks pass
        for rid, text, md in zip(ids, chunks, metadata):
            self.meta[rid] = {"text": text, **md}
        self.next_id += len(v)
        return ids

    # ---------- READ ----------
    def get(self, rid):
        """Return {id, text, ..., vector} for one id, or None."""
        if rid not in self.meta:
            return None
        return {"id": rid, **self.meta[rid], "vector": self.index.reconstruct(rid)}

    def search(self, query_vector, top_k=3):
        """Nearest records to a query vector -> [(id, score, record)]."""
        scores, ids = self.index.search(_prep(query_vector), top_k)
        return [(int(i), float(s), self.meta[int(i)])
                for s, i in zip(scores[0], ids[0]) if i != -1]

    def count(self):
        return self.index.ntotal

    # ---------- UPDATE ----------
    def update(self, rid, vector=None, text=None, metadata=None):
        """Change a record's vector, text and/or metadata. Id stays the same."""
        if rid not in self.meta:
            raise KeyError(f"id {rid} not found")
        if vector is not None:
            self.index.remove_ids(np.array([rid], dtype="int64"))
            self.index.add_with_ids(_prep(vector), np.array([rid], dtype="int64"))
        if text is not None:
            self.meta[rid]["text"] = text
        if metadata:
            self.meta[rid].update(metadata)

    # ---------- DELETE ----------
    def delete(self, ids):
        """Remove records by id (int or list). Returns how many were removed."""
        ids = [ids] if isinstance(ids, int) else list(ids)
        ids = [i for i in ids if i in self.meta]
        if ids:
            self.index.remove_ids(np.array(ids, dtype="int64"))
            for i in ids:
                del self.meta[i]
        return len(ids)

    def delete_by_source(self, source):
        """Remove every record whose metadata 'source' equals `source` (makes re-ingestion safe)."""
        ids = [i for i, m in self.meta.items() if m.get("source") == source]
        return self.delete(ids)

    # ---------- PERSIST ----------
    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump({"next_id": self.next_id, "meta": self.meta}, f, ensure_ascii=False)


# if __name__ == "__main__":
#     # demo with random vectors; replace with your own `vectors` (n, dim) and `chunks` (list[str])
#     rng = np.random.default_rng(0)
#     vectors = rng.normal(size=(5, 384)).astype("float32")
#     chunks = [f"chunk {i}" for i in range(5)]

#     db = FaissStore(dim=384)
#     ids = db.add(vectors, chunks, metadata=[{"source": "doc.txt"}] * 5)   # Create
#     print("added", ids, "count =", db.count())
#     print("get 2     ->", db.get(2)["text"])                              # Read
#     print("search    ->", db.search(vectors[3], top_k=1)[0][2]["text"])   # Read
#     db.update(2, text="chunk 2 (edited)", vector=rng.normal(size=384))    # Update
#     print("updated   ->", db.get(2)["text"])
#     print("deleted   ->", db.delete([0, 4]), "count =", db.count())       # Delete
#     db.save()
#     print("reopened  ->", FaissStore().count(), "records")
