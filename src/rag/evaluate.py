"""Retrieval evaluation.   python -m rag.evaluate --embedder tfidf
Builds an index per embedder and reports Recall@k and MRR against eval/qa.json.
Each eval item lists the source file that contains the answer and a key phrase that must appear in a hit.
"""
import argparse
import json

from .chunking import load_corpus
from .config import Config
from .embeddings import make_embedder
from .index import VectorIndex


def evaluate(index: VectorIndex, items: list[dict], k: int) -> dict:
    hit_at_k, rr = 0, 0.0
    for it in items:
        results = index.search(it["question"], k)
        rank = next((r for r, (c, _) in enumerate(results, 1)
                     if c.source == it["source"] and it["key_phrase"].lower() in c.text.lower()), None)
        if rank:
            hit_at_k += 1
            rr += 1 / rank
    n = len(items)
    return {f"recall@{k}": round(hit_at_k / n, 3), "mrr": round(rr / n, 3), "n": n}


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="data/docs")
    p.add_argument("--qa", default="eval/qa.json")
    p.add_argument("--embedder", nargs="+", default=["tfidf", "sbert"])
    p.add_argument("--k", type=int, default=cfg.top_k)
    args = p.parse_args()

    items = json.load(open(args.qa, encoding="utf-8"))
    chunks = load_corpus(args.docs, cfg.chunk_words, cfg.chunk_overlap)
    print(f"{len(chunks)} chunks, {len(items)} eval questions")
    for kind in args.embedder:
        try:
            idx = VectorIndex.build(chunks, make_embedder(kind, cfg.sbert_model))
        except Exception as e:  # e.g. model not downloadable
            print(f"{kind:>6}: skipped ({type(e).__name__}: {e})")
            continue
        print(f"{kind:>6}: {evaluate(idx, items, args.k)}")


if __name__ == "__main__":
    main()
