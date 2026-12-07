from dataclasses import dataclass

from .config import Config
from .index import VectorIndex
from .llm import make_llm


@dataclass
class Answer:
    text: str
    sources: list[dict]
    answered: bool


class RAGPipeline:
    def __init__(self, index: VectorIndex, llm, cfg: Config | None = None):
        self.index, self.llm, self.cfg = index, llm, cfg or Config()

    @classmethod
    def from_disk(cls, cfg: Config | None = None) -> "RAGPipeline":
        cfg = cfg or Config()
        return cls(VectorIndex.load(cfg.index_dir), make_llm(cfg.llm_model), cfg)

    def ask(self, question: str) -> Answer:
        hits = self.index.search(question, self.cfg.top_k)
        hits = [(c, s) for c, s in hits if s >= self.cfg.min_score]
        if not hits:  # refuse instead of letting the LLM improvise
            return Answer("I couldn't find anything relevant in the documents.", [], False)
        context = "\n\n".join(f"[{i}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits, 1))
        text = self.llm.generate(question, context)
        sources = [{"n": i, "source": c.source, "score": round(s, 3), "text": c.text}
                   for i, (c, s) in enumerate(hits, 1)]
        return Answer(text, sources, True)
