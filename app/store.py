"""Steps 5-6: hybrid index (dense + BM25) and in-memory vector store."""
import math
import uuid
from collections import Counter

import numpy as np

from .chunking import chunk_text, extract_pages, tokenize
from .config import FUSION_WEIGHT, MIN_SIMILARITY
from .embeddings import make_embedder


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean() if len(docs) else 1.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(query):
            if t not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class Store:
    def __init__(self):
        self.embedder = make_embedder()
        self.min_similarity = (MIN_SIMILARITY if MIN_SIMILARITY is not None
                               else self.embedder.default_min_similarity)
        self.docs: dict[str, dict] = {}
        self.chunks: list[dict] = []
        self.vectors = np.zeros((0, 1))
        self.bm25: BM25 | None = None

    # -- indexing -----------------------------------------------------
    def add(self, filename: str, data: bytes) -> dict:
        pages = extract_pages(filename, data)
        if not pages:
            raise ValueError(f"No extractable text in {filename} (scanned PDFs need OCR)")
        doc_id = uuid.uuid4().hex[:8]
        new = []
        for p in pages:
            for text in chunk_text(p["text"]):
                new.append({"chunk_id": f"{doc_id}-{len(new)}", "doc_id": doc_id,
                            "doc_name": filename, "page": p["page"], "text": text})
        self.docs[doc_id] = {"doc_id": doc_id, "doc_name": filename, "chunks": len(new)}
        self.chunks.extend(new)
        self._reindex(new_only=None if self.embedder.needs_fit else new)
        return self.docs[doc_id]

    def delete(self, doc_id: str) -> bool:
        if doc_id not in self.docs:
            return False
        del self.docs[doc_id]
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        if self.embedder.needs_fit:
            self._reindex()
        else:
            self.vectors = self.vectors[keep] if keep else np.zeros((0, 1))
            self._build_bm25()
        return True

    def _build_bm25(self):
        self.bm25 = BM25([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

    def _reindex(self, new_only=None):
        texts = [c["text"] for c in self.chunks]
        if new_only is None:  # full (re)embed
            self.embedder.fit(texts)
            self.vectors = self.embedder.encode(texts) if texts else np.zeros((0, 1))
        else:
            v = self.embedder.encode([c["text"] for c in new_only])
            self.vectors = v if not len(self.vectors) else np.vstack([self.vectors, v])
        self._build_bm25()

    # -- search -------------------------------------------------------
    def search(self, query: str, k: int) -> list[dict]:
        """Hybrid search: dense cosine + BM25 fused by weighted reciprocal rank."""
        if not self.chunks:
            return []
        dense = (self.vectors @ self.embedder.encode([query])[0]).astype(float)
        lex = self.bm25.scores(tokenize(query)) if self.bm25 else np.zeros(len(self.chunks))
        d_rank = np.empty(len(dense), int); d_rank[np.argsort(-dense)] = np.arange(len(dense))
        l_rank = np.empty(len(lex), int); l_rank[np.argsort(-lex)] = np.arange(len(lex))
        fused = FUSION_WEIGHT / (60 + d_rank) + (1 - FUSION_WEIGHT) / (60 + l_rank) * (lex > 0)
        order = np.argsort(-fused)[:k]
        return [{**self.chunks[i], "similarity": round(float(dense[i]), 4)} for i in order]


store = Store()
