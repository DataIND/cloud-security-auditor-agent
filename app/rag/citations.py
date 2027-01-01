"""Citations that a model cannot invent.

Each guidance sentence gets a short ID such as ``G2.1``. The model answers with IDs only, and code looks up
the sentence. A quote is therefore always the exact source text, and an unknown ID is simply rejected.
"""

from pydantic import BaseModel

from app.rag.corpus import Chunk


class Citation(BaseModel):
    title: str
    section: str
    url: str
    publisher: str
    quote: str


class CitableGuidance:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._sentences = {
            f"G{c}.{s}": (chunk, sentence)
            for c, chunk in enumerate(chunks, start=1)
            for s, sentence in enumerate(chunk.sentences, start=1)
        }

    @property
    def ids(self) -> list[str]:
        return list(self._sentences)

    def prompt(self) -> str:
        """Guidance with one ID per sentence, ready for a prompt."""
        parts = []
        for index, chunk in enumerate(self.chunks, start=1):
            lines = [f"[G{index}.{n}] {text}" for n, text in enumerate(chunk.sentences, start=1)]
            parts.append(f"{chunk.title} - {chunk.section}\n" + "\n".join(lines))
        return "<guidance>\n" + "\n\n".join(parts) + "\n</guidance>"

    def resolve(self, ids: list[str]) -> tuple[list[Citation], list[str]]:
        """Return the cited sentences and any ID that does not exist."""
        citations, unknown = [], []
        for citation_id in dict.fromkeys(item.strip().strip("[]") for item in ids):
            if citation_id not in self._sentences:
                unknown.append(citation_id)
                continue
            chunk, sentence = self._sentences[citation_id]
            citations.append(
                Citation(
                    title=chunk.title,
                    section=chunk.section,
                    url=chunk.url,
                    publisher=chunk.publisher,
                    quote=sentence,
                )
            )
        return citations, unknown

    def first_sentences(self, limit: int = 2) -> list[Citation]:
        """Default citations for text that was not written by a model."""
        return self.resolve([f"G{index}.1" for index in range(1, len(self.chunks) + 1)][:limit])[0]
