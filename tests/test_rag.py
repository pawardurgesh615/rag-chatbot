import json
import tempfile
import unittest

from rag.chunking import chunk_document, load_corpus, split_words
from rag.config import Config
from rag.embeddings import make_embedder
from rag.evaluate import evaluate
from rag.index import VectorIndex
from rag.llm import ExtractiveLLM
from rag.pipeline import RAGPipeline


def build(kind="tfidf"):
    chunks = load_corpus("data/docs", 120, 30)
    return VectorIndex.build(chunks, make_embedder(kind, ""))


class ChunkingTests(unittest.TestCase):
    def test_overlap_and_coverage(self):
        words = [f"w{i}" for i in range(250)]
        parts = split_words(" ".join(words), 100, 20)
        self.assertEqual(parts[0].split()[0], "w0")
        self.assertEqual(parts[-1].split()[-1], "w249")
        # consecutive chunks share exactly `overlap` words
        self.assertEqual(parts[0].split()[-20:], parts[1].split()[:20])

    def test_bad_overlap(self):
        with self.assertRaises(ValueError):
            split_words("a b c", 5, 5)

    def test_heading_split(self):
        chunks = chunk_document("# A\nfoo bar\n\n## B\nbaz qux", "x.md")
        self.assertEqual(len(chunks), 2)


class RetrievalTests(unittest.TestCase):
    def test_eval_recall(self):
        items = json.load(open("eval/qa.json"))
        res = evaluate(build(), items, k=4)
        self.assertGreaterEqual(res["recall@4"], 0.8)

    def test_save_load_roundtrip(self):
        idx = build()
        with tempfile.TemporaryDirectory() as d:
            idx.save(d, "tfidf", "")
            loaded = VectorIndex.load(d)
        a = idx.search("parental leave", 1)[0][0].text
        b = loaded.search("parental leave", 1)[0][0].text
        self.assertEqual(a, b)


class PipelineTests(unittest.TestCase):
    def test_answers_with_sources(self):
        rag = RAGPipeline(build(), ExtractiveLLM(), Config(min_score=0.05))
        ans = rag.ask("How many vacation days do I get?")
        self.assertTrue(ans.answered)
        self.assertEqual(ans.sources[0]["source"], "leave_and_benefits.md")

    def test_refuses_when_irrelevant(self):
        rag = RAGPipeline(build(), ExtractiveLLM(), Config(min_score=0.05))
        ans = rag.ask("zzzz qqqq xxxx")
        self.assertFalse(ans.answered)
        self.assertEqual(ans.sources, [])


if __name__ == "__main__":
    unittest.main()
