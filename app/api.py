"""FastAPI service.  uvicorn app.api:app --reload   (run with PYTHONPATH=src)"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline

app = FastAPI(title="RAG Chatbot", version="1.0")
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = RAGPipeline.from_disk()
        except FileNotFoundError:
            raise HTTPException(503, "Index not built. Run: python -m rag.ingest")
    return _pipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    ans = get_pipeline().ask(req.question)
    return {"answer": ans.text, "answered": ans.answered, "sources": ans.sources}
