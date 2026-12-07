import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    embedder: str = os.getenv("RAG_EMBEDDER", "sbert")  # "sbert" or "tfidf"
    sbert_model: str = os.getenv("RAG_SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    llm_model: str = os.getenv("RAG_MODEL", "claude-sonnet-4-6")
    chunk_words: int = int(os.getenv("RAG_CHUNK_WORDS", "120"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "30"))
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    index_dir: str = os.getenv("RAG_INDEX_DIR", "index_store")
    # Chunks scoring below this cosine similarity are treated as "not relevant".
    min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.05"))
