"""Small knowledge base built from Markdown files, with BM25 search."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

STOPWORDS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
    "und", "oder", "aber", "ist", "sind", "war", "wird", "werden", "kann",
    "ich", "du", "er", "sie", "es", "wir", "ihr", "mein", "meine", "meinen",
    "meiner", "mich", "mir", "dein", "deine", "wie", "was", "wo", "wann",
    "wer", "warum", "wieso", "bei", "mit", "von", "zu", "zum", "zur", "auf",
    "für", "fuer", "im", "in", "an", "am", "auch", "nicht", "nur", "noch",
    "dass", "als", "wenn", "hat", "habe", "haben", "bitte", "mal", "man",
    "kann", "kannst", "können", "muss", "soll", "ob", "so", "da", "dort",
}

STEM_LEN = 6  # crude "stemming": only the first characters count


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zäöüß0-9]+", text.lower())
    return [t[:STEM_LEN] for t in tokens if len(t) > 1 and t not in STOPWORDS]


@dataclass
class Chunk:
    id: str
    file: str
    heading: str
    text: str
    tokens: list[str] = field(repr=False, default_factory=list)


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tf = [Counter(c.tokens) for c in chunks]
        self._avg_len = (
            sum(len(c.tokens) for c in chunks) / len(chunks) if chunks else 0.0
        )
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {
            term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()
        }

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_dir(cls, path: str | Path) -> "KnowledgeBase":
        chunks: list[Chunk] = []
        for md in sorted(Path(path).glob("*.md")):
            chunks.extend(_split_markdown(md))
        if not chunks:
            raise ValueError(f"No Markdown sections found in {path}")
        return cls(chunks)

    # -- search ------------------------------------------------------------
    def search(
        self, query: str, k: int = 3, min_score: float = 0.0
    ) -> list[tuple[Chunk, float]]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[Chunk, float]] = []
        for chunk, tf in zip(self.chunks, self._tf):
            length = len(chunk.tokens) or 1
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if not f:
                    continue
                denom = f + k1 * (1 - b + b * length / (self._avg_len or 1))
                score += self._idf[term] * f * (k1 + 1) / denom
            if score > 0 and score >= min_score:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def get(self, chunk_id: str) -> Chunk | None:
        for c in self.chunks:
            if c.id == chunk_id:
                return c
        return None


def _split_markdown(path: Path) -> list[Chunk]:
    """Splits a file at '## ' headings. The '# ' title is kept as context."""
    text = path.read_text(encoding="utf-8")
    title = ""
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for line in text.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            current = (line[3:].strip(), [])
            sections.append(current)
        elif current is not None:
            current[1].append(line)
    chunks = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        full = f"{title} - {heading}\n{body}" if title else f"{heading}\n{body}"
        chunks.append(
            Chunk(
                id=f"{path.name}#{heading}",
                file=path.name,
                heading=heading,
                text=full,
                tokens=tokenize(full),
            )
        )
    return chunks
