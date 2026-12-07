"""Build the index:  python -m rag.ingest --docs data/docs"""
import argparse

from .chunking import load_corpus
from .config import Config
from .embeddings import make_embedder
from .index import VectorIndex


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--embedder", default=cfg.embedder, choices=["sbert", "tfidf"])
    p.add_argument("--out", default=cfg.index_dir)
    args = p.parse_args()

    chunks = load_corpus(args.docs, cfg.chunk_words, cfg.chunk_overlap)
    if not chunks:
        raise SystemExit(f"No .md/.txt documents found in {args.docs}")
    index = VectorIndex.build(chunks, make_embedder(args.embedder, cfg.sbert_model))
    index.save(args.out, args.embedder, cfg.sbert_model)
    print(f"Indexed {len(chunks)} chunks from {args.docs} with '{args.embedder}' -> {args.out}")


if __name__ == "__main__":
    main()
