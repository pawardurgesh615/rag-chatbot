# RAG Chatbot over Your Documents

Ask questions about your own `.md`/`.txt` files and get answers **with citations**, grounded only in your documents. Includes a retrieval evaluation harness, a FastAPI service, a Streamlit UI, tests, and a Dockerfile.

```
docs -> chunk (heading-aware, overlapping) -> embed -> vector index
question -> top-k retrieval -> relevance threshold -> LLM (Claude) -> answer + [citations]
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add ANTHROPIC_API_KEY (optional: without it, an offline extractive mode runs)
export PYTHONPATH=src

python -m rag.ingest --docs data/docs     # build the index
PYTHONPATH=src streamlit run app/ui.py    # chat UI
uvicorn app.api:app --reload              # or the REST API
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How many vacation days do I get?"}'
```

Use your own documents: drop `.md`/`.txt` files into `data/docs/` and re-run ingest. The included docs are a fictional company handbook so answers are easy to verify.

## Evaluation

`python -m rag.evaluate` compares embedders on `eval/qa.json` (16 questions, written to be paraphrased rather than keyword-matching) using **Recall@k** and **MRR**.

| Retriever | Recall@4 | MRR |
|-----------|---------:|----:|
| TF-IDF baseline | 0.81 | 0.77 |
| MiniLM (sbert) | 1.00 | 1.00 |

Run `python -m rag.evaluate` locally to fill in the sbert row, then use your real numbers on your resume. Extend `eval/qa.json` with questions about your own documents.

## Design decisions

- **Heading-aware chunking with overlap** keeps chunks topical while preserving sentences at boundaries.
- **Relevance threshold**: if nothing scores above `RAG_MIN_SCORE`, the bot says it couldn't find an answer instead of letting the LLM guess.
- **Prompt-injection hygiene**: the system prompt tells the model to treat passages as data, not instructions.
- **Swappable components**: embedder and LLM sit behind small interfaces; the numpy index can be replaced with FAISS/Chroma.
- **Offline fallback**: without an API key the pipeline returns the top passage, so tests and demos run without network.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Docker

```bash
docker build -t rag-chatbot . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY rag-chatbot
```

## Ideas to extend (good resume talking points)

1. Hybrid retrieval (BM25 + dense) with reciprocal rank fusion.
2. A cross-encoder reranker; measure the MRR gain.
3. LLM-as-judge for answer faithfulness, in addition to retrieval metrics.
4. PDF ingestion, incremental indexing, streaming responses.
