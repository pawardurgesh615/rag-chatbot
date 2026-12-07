"""Embedder backends behind one interface.

- sbert: dense semantic embeddings (default, best quality)
- tfidf: lexical baseline, no model download. Used for tests and as an eval baseline.
"""
import pickle

import numpy as np


class Embedder:
    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...  # L2-normalised rows


class TfidfEmbedder(Embedder):
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts):
        self.vec.fit(texts)

    def encode(self, texts):
        return self.vec.transform(texts).toarray().astype("float32")  # already L2-normalised


class SbertEmbedder(Embedder):
    name = "sbert"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):  # pretrained, nothing to fit
        pass

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).astype("float32")


def make_embedder(kind: str, sbert_model: str) -> Embedder:
    if kind == "tfidf":
        return TfidfEmbedder()
    if kind == "sbert":
        return SbertEmbedder(sbert_model)
    raise ValueError(f"Unknown embedder: {kind}")
