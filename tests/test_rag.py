"""Corpus, hybrid search and citations."""

import hashlib
import math

import pytest
from qdrant_client import QdrantClient

from app.checks.catalog import CHECKS
from app.rag.citations import CitableGuidance
from app.rag.corpus import CorpusError, load_corpus, parse_document
from app.rag.search import GuidanceSearch, VectorStore, tokenize


class HashEmbedder:
    """Deterministic bag-of-words vectors, so tests need no model download."""

    name = "hash"

    def _vector(self, text):
        vector = [0.0] * 256
        for token in tokenize(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1
        norm = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(scope="module")
def chunks():
    return load_corpus("app/rag/corpus")


@pytest.fixture
def store(chunks):
    return VectorStore(QdrantClient(":memory:"), HashEmbedder(), "guidance", chunks)


def test_every_check_has_guidance(chunks):
    search = GuidanceSearch(chunks)
    for check in CHECKS.values():
        results = search.search(check.guidance_query, 4, check.id)
        assert len(results) >= 3
        assert all(check.id in chunk.checks for chunk in results)


def test_chunk_ids_are_unique(chunks):
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_index_is_written_once_and_replaced_on_change(store, chunks):
    assert store.ensure_index() is True
    assert store.ensure_index() is False
    newer = VectorStore(store._client, HashEmbedder(), "guidance", chunks[:-1])
    assert newer.collection != store.collection
    newer.ensure_index()
    assert newer.delete_old_versions() == [store.collection]


def test_hybrid_search_filters_by_check(store, chunks):
    store.ensure_index()
    results = GuidanceSearch(chunks, store).search("rotate old keys", 5, "iam_old_access_key")
    assert results and all("iam_old_access_key" in chunk.checks for chunk in results)


def test_search_survives_a_vector_store_outage(chunks):
    class Broken:
        def search(self, *args):
            raise ConnectionError

    class BrokenReranker:
        def scores(self, query, texts):
            raise RuntimeError

    assert GuidanceSearch(chunks, Broken(), BrokenReranker()).search("public bucket", 3)


def test_reranker_decides_the_final_order(chunks):
    class PreferRoles:
        def scores(self, query, texts):
            return [float("temporary credentials" in text) for text in texts]

    top = GuidanceSearch(chunks, None, PreferRoles()).search("access keys rotate roles", 1)[0]
    assert "temporary credentials" in top.search_text


def test_citations_return_exact_source_text(chunks):
    guidance = CitableGuidance(chunks[:2])
    citations, unknown = guidance.resolve(["G1.1", "[G2.1]", "G1.1", "G9.9"])
    assert [c.quote for c in citations] == [chunks[0].sentences[0], chunks[1].sentences[0]]
    assert unknown == ["G9.9"]


@pytest.mark.parametrize(
    "text",
    [
        "no front matter",
        "---\ntitle: x\n---\n## a\nb",
        "---\ntitle: x\nurl: http://x\npublisher: y\n---\n## a\nb",
        "---\ntitle: x\nurl: https://x\npublisher: y\nchecks: [nope]\n---\n## a\nb",
    ],
)
def test_malformed_documents_are_rejected(tmp_path, text):
    path = tmp_path / "doc.md"
    path.write_text(text)
    with pytest.raises(CorpusError):
        parse_document(path)


def test_long_sections_are_split_with_overlap(tmp_path):
    sentences = " ".join(f"Sentence number {n} explains something about storage." for n in range(60))
    path = tmp_path / "doc.md"
    path.write_text(f"---\ntitle: x\nurl: https://x\npublisher: y\n---\n## Long\n{sentences}")
    pieces = parse_document(path)
    assert len(pieces) > 1
    assert pieces[0].sentences[-1] == pieces[1].sentences[0]


def test_search_recovers_after_a_bad_start(settings, monkeypatch):
    from app.rag import search as module

    class Store:
        def ensure_index(self):
            return True

    attempts = []

    def build_store(settings, chunks):
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError
        return Store()

    monkeypatch.setattr(module, "build_store", build_store)
    monkeypatch.setattr(module, "_instance", None)
    settings.qdrant_url = "http://qdrant"
    assert module.get_search(settings).degraded
    assert module.get_search(settings).degraded, "it must not try again on every request"
    monkeypatch.setattr(module, "_retry_at", 0)
    assert not module.get_search(settings).degraded
    assert len(attempts) == 2
