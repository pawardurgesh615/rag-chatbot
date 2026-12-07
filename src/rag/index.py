import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder, make_embedder


class VectorIndex:
    """Exact cosine-similarity search over normalised vectors (dot product).

    For a few hundred thousand chunks exact search in numpy is fast enough; swap in
    FAISS or Chroma behind this same interface if the corpus grows.
    """

    def __init__(self, embedder: Embedder, chunks: list[Chunk], vectors: np.ndarray):
        self.embedder, self.chunks, self.vectors = embedder, chunks, vectors

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        return cls(embedder, chunks, embedder.encode(texts))

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        q = self.embedder.encode([query])[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: str, kind: str, sbert_model: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]), encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"embedder": kind, "sbert_model": sbert_model}))
        if kind == "tfidf":  # the fitted vocabulary is part of the index
            with open(d / "tfidf.pkl", "wb") as f:
                pickle.dump(self.embedder, f)

    @classmethod
    def load(cls, directory: str) -> "VectorIndex":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        vectors = np.load(d / "vectors.npy")
        if meta["embedder"] == "tfidf":
            with open(d / "tfidf.pkl", "rb") as f:
                embedder = pickle.load(f)  # local file we wrote ourselves
        else:
            embedder = make_embedder(meta["embedder"], meta["sbert_model"])
        return cls(embedder, chunks, vectors)
