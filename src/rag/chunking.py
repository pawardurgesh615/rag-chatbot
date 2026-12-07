import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Sliding word window. Overlap keeps sentences that straddle a boundary retrievable."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(text: str, source: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split on markdown headings first so chunks stay topically coherent, then window."""
    sections = re.split(r"\n(?=#{1,3} )", text)
    chunks: list[Chunk] = []
    for section in sections:
        for piece in split_words(section.strip(), size, overlap):
            chunks.append(Chunk(text=piece, source=source, chunk_id=len(chunks)))
    return chunks


def load_corpus(docs_dir: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        for c in chunk_document(path.read_text(encoding="utf-8"), path.name, size, overlap):
            chunks.append(Chunk(c.text, c.source, len(chunks)))
    return chunks
