"""Loads guidance documents and splits them into citable sentences."""

import hashlib
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import yaml

from app.checks.catalog import CHECKS

MAX_CHUNK_CHARS = 1200


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    section: str
    text: str
    url: str
    publisher: str
    checks: tuple[str, ...]

    @cached_property
    def sentences(self) -> list[str]:
        return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", self.text) if s]

    @property
    def search_text(self) -> str:
        return f"{self.title}. {self.section}. {self.text}"


class CorpusError(ValueError):
    """A guidance document is malformed."""


def load_corpus(directory: str | Path) -> list[Chunk]:
    chunks = [chunk for path in sorted(Path(directory).glob("*.md")) for chunk in parse_document(path)]
    if not chunks:
        raise CorpusError(f"No guidance documents in {directory}")
    return chunks


def parse_document(path: Path) -> list[Chunk]:
    try:
        _, front_matter, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = yaml.safe_load(front_matter)
        title, url, publisher = str(meta["title"]), str(meta["url"]), str(meta["publisher"])
        checks = tuple(meta.get("checks", []))
    except (ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise CorpusError(f"{path.name}: needs front matter with title, url and publisher") from exc
    if unknown := set(checks) - set(CHECKS):
        raise CorpusError(f"{path.name}: unknown checks {sorted(unknown)}")
    if not url.startswith("https://"):
        raise CorpusError(f"{path.name}: url must start with https://")

    chunks = []
    for part in re.split(r"^## ", body, flags=re.M)[1:]:
        section, _, text = part.partition("\n")
        slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
        for index, piece in enumerate(_split(" ".join(text.split()))):
            chunk_id = f"{path.stem}#{slug}" + (f"-{index + 1}" if index else "")
            chunks.append(Chunk(chunk_id, title, section.strip(), piece, url, publisher, checks))
    return chunks


def _split(text: str) -> list[str]:
    """Split long sections at sentence ends, repeating one sentence so that context is not lost."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[list[str]] = [[]]
    for sentence in sentences:
        if pieces[-1] and len(" ".join([*pieces[-1], sentence])) > MAX_CHUNK_CHARS:
            pieces.append([pieces[-1][-1]])
        pieces[-1].append(sentence)
    return [" ".join(piece) for piece in pieces if piece and piece != [""]]


def corpus_version(chunks: list[Chunk], embedding_model: str) -> str:
    """Changes whenever the content or the embedding model changes."""
    digest = hashlib.sha256(embedding_model.encode())
    for chunk in chunks:
        digest.update(repr((chunk.id, chunk.search_text, chunk.url, chunk.checks)).encode())
    return digest.hexdigest()[:12]
