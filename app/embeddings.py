"""Step 4: embeddings. Local sentence-transformers if installed, else TF-IDF fallback."""
import numpy as np

from .config import EMBED_BACKEND, EMBED_MODEL
from .chunking import tokenize


def _norm(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


class STEmbedder:
    name = "st"
    needs_fit = False
    default_min_similarity = 0.30

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer
        self.model_name = model
        self.model = SentenceTransformer(model)

    def fit(self, texts):  # no-op
        pass

    def encode(self, texts: list[str]) -> np.ndarray:
        return _norm(np.asarray(self.model.encode(texts, batch_size=32)))


class TfidfEmbedder:
    """Lexical fallback. Must be refit when the corpus changes."""
    name = "tfidf"
    needs_fit = True
    default_min_similarity = 0.05

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.model_name = "tfidf"
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False,
                                   token_pattern=None, sublinear_tf=True)
        self.fitted = False

    def fit(self, texts: list[str]):
        if texts:
            self.vec.fit(texts)
            self.fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            return np.zeros((len(texts), 1))
        return _norm(self.vec.transform(texts).toarray())


def make_embedder():
    if EMBED_BACKEND in ("auto", "st"):
        try:
            return STEmbedder(EMBED_MODEL)
        except Exception as e:  # not installed or model unavailable
            if EMBED_BACKEND == "st":
                raise
            print(f"[embeddings] sentence-transformers unavailable ({e}); using TF-IDF fallback")
    return TfidfEmbedder()
