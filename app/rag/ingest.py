"""Build the vector index: ``python -m app.rag.ingest``."""

from app.config import get_settings
from app.rag.corpus import load_corpus
from app.rag.search import build_store


def main() -> None:
    settings = get_settings()
    if not settings.qdrant_url:
        raise SystemExit("QDRANT_URL is not set")
    chunks = load_corpus(settings.rag_corpus_dir)
    store = build_store(settings, chunks)
    written = store.ensure_index()
    removed = store.delete_old_versions()
    print(f"{store.collection}: {len(chunks)} chunks, {'indexed' if written else 'already up to date'}")
    if removed:
        print(f"Removed old versions: {', '.join(removed)}")


if __name__ == "__main__":
    main()
