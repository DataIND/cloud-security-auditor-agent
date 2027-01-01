"""Hybrid search: vectors and BM25, merged with reciprocal rank fusion, then reranked.

Every stage is optional at run time. If Qdrant or a model is unavailable, search continues with BM25, which
runs in memory on the same documents, so an outage lowers quality instead of stopping an audit.
"""

import math
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import structlog
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.rag.corpus import Chunk, corpus_version, load_corpus

log = structlog.get_logger()

CANDIDATES = 12
RRF_K = 60
STOPWORDS = frozenset(
    """
    a an and are as at be been but by can do does for from has have how i if in into is it its me my not of on
    or should so than that the their them then there these this to was we what when where which who why will
    with you your
    """.split()  # noqa: SIM905
)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model: str, cache_dir: str) -> None:
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedReranker:
    def __init__(self, model: str, cache_dir: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model, cache_dir=cache_dir)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self._model.rerank(query, texts))


def tokenize(text: str) -> list[str]:
    """Lower-case words without stopwords, with simple endings removed so "rotating" meets "rotate"."""
    words = re.findall(r"[a-z0-9]+(?:[./:][a-z0-9]+)*", text.lower())
    return [_stem(word) for word in words if word not in STOPWORDS]


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and word.isalpha():
            return word[: -len(ending)]
    return word


class Bm25:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1, self._b = k1, b
        self._chunks = list(chunks)
        self._counts = [Counter(tokenize(chunk.search_text)) for chunk in chunks]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._average = sum(self._lengths) / max(1, len(self._lengths))
        frequency = Counter(token for counts in self._counts for token in counts)
        total = len(self._chunks)
        self._idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in frequency.items()}

    def search(self, query: str, check_id: str | None, limit: int) -> list[str]:
        terms = set(tokenize(query))
        scored = []
        for chunk, counts, length in zip(self._chunks, self._counts, self._lengths, strict=True):
            if check_id and check_id not in chunk.checks:
                continue
            norm = self._k1 * (1 - self._b + self._b * length / self._average)
            score = sum(
                self._idf[t] * counts[t] * (self._k1 + 1) / (counts[t] + norm) for t in terms if counts[t]
            )
            if score > 0:
                scored.append((score, chunk.id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [chunk_id for _, chunk_id in scored[:limit]]


class VectorStore:
    """Qdrant collection whose name contains the corpus version.

    A new corpus is written to a new collection, so searches never see a half-updated index.
    """

    def __init__(self, client: QdrantClient, embedder: Embedder, prefix: str, chunks: list[Chunk]) -> None:
        self._client, self._embedder, self._chunks = client, embedder, chunks
        self._prefix = prefix
        self.collection = f"{prefix}-{corpus_version(chunks, embedder.name)}"

    def is_ready(self) -> bool:
        if not self._client.collection_exists(self.collection):
            return False
        return self._client.count(self.collection).count == len(self._chunks)

    def ensure_index(self) -> bool:
        """Create the index if it is missing or incomplete. Returns True when it wrote anything."""
        if self.is_ready():
            return False
        vectors = self._embedder.embed_documents([chunk.search_text for chunk in self._chunks])
        if not self._client.collection_exists(self.collection):
            params = models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
            try:
                self._client.create_collection(self.collection, vectors_config=params)
            except Exception:
                # Another worker may have created it first. The upsert below is idempotent.
                if not self._client.collection_exists(self.collection):
                    raise
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.id)),
                vector=vector,
                payload={"chunk_id": chunk.id, "checks": list(chunk.checks)},
            )
            for chunk, vector in zip(self._chunks, vectors, strict=True)
        ]
        self._client.upsert(self.collection, points=points, wait=True)
        return True

    def delete_old_versions(self) -> list[str]:
        old = [
            c.name
            for c in self._client.get_collections().collections
            if c.name.startswith(f"{self._prefix}-") and c.name != self.collection
        ]
        for name in old:
            self._client.delete_collection(name)
        return old

    def search(self, query: str, check_id: str | None, limit: int) -> list[str]:
        condition = None
        if check_id:
            match = models.FieldCondition(key="checks", match=models.MatchValue(value=check_id))
            condition = models.Filter(must=[match])
        response = self._client.query_points(
            self.collection,
            query=self._embedder.embed_query(query),
            query_filter=condition,
            limit=limit,
            with_payload=True,
        )
        return [point.payload["chunk_id"] for point in response.points if point.payload]


class GuidanceSearch:
    def __init__(
        self, chunks: list[Chunk], store: VectorStore | None = None, reranker: Reranker | None = None
    ) -> None:
        self._by_id = {chunk.id: chunk for chunk in chunks}
        self._bm25 = Bm25(chunks)
        self._store = store
        self._reranker = reranker
        self.degraded = False

    def search(self, query: str, top_k: int, check_id: str | None = None) -> list[Chunk]:
        rankings = [self._bm25.search(query, check_id, CANDIDATES)]
        if self._store:
            try:
                rankings.append(self._store.search(query, check_id, CANDIDATES))
            except Exception as exc:
                log.warning("vector_search_failed", error=type(exc).__name__)
        fused: dict[str, float] = {}
        for ranking in rankings:
            for position, chunk_id in enumerate(ranking):
                if chunk_id in self._by_id:
                    fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (RRF_K + position + 1)
        ordered = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))[:CANDIDATES]
        return self._rerank(query, [self._by_id[chunk_id] for chunk_id in ordered])[:top_k]

    def _rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        if not self._reranker or len(chunks) < 2:
            return chunks
        try:
            scores = self._reranker.scores(query, [chunk.search_text for chunk in chunks])
        except Exception as exc:
            log.warning("rerank_failed", error=type(exc).__name__)
            return chunks
        return [chunk for _, chunk in sorted(zip(scores, chunks, strict=True), key=lambda pair: -pair[0])]


_instance: GuidanceSearch | None = None
_retry_at = 0.0
RETRY_SECONDS = 600
_lock = threading.Lock()


def build_store(settings: Settings, chunks: list[Chunk]) -> VectorStore:
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        timeout=10,
    )
    embedder = FastEmbedEmbedder(settings.embedding_model, settings.model_cache_dir)
    return VectorStore(client, embedder, settings.qdrant_collection, chunks)


def build_search(settings: Settings) -> GuidanceSearch:
    chunks = load_corpus(settings.rag_corpus_dir)
    store: VectorStore | None = None
    reranker: Reranker | None = None
    if settings.qdrant_url:
        try:
            store = build_store(settings, chunks)
            store.ensure_index()
        except Exception as exc:
            log.warning("vector_search_disabled", error=type(exc).__name__, detail=str(exc)[:200])
            store = None
    if settings.reranker_model:
        try:
            reranker = FastEmbedReranker(settings.reranker_model, settings.model_cache_dir)
        except Exception as exc:
            log.warning("reranker_disabled", error=type(exc).__name__, detail=str(exc)[:200])
    search = GuidanceSearch(chunks, store, reranker)
    search.degraded = bool((settings.qdrant_url and not store) or (settings.reranker_model and not reranker))
    return search


def get_search(settings: Settings) -> GuidanceSearch:
    """One shared instance per process, because the models are slow to load.

    If Qdrant or a model was missing at first, this tries again after a while.
    """
    global _instance, _retry_at
    with _lock:
        if _instance is None or (_instance.degraded and time.monotonic() > _retry_at):
            _instance = build_search(settings)
            _retry_at = time.monotonic() + RETRY_SECONDS
        return _instance
