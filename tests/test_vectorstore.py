import pytest

from caregraph.rag import Document, HashingEmbedder, InMemoryVectorStore, make_vector_store
from caregraph.rag.vectorstore import VectorStore


def test_factory_returns_memory_store_by_default() -> None:
    store = make_vector_store(HashingEmbedder(dim=32), backend="memory")
    assert isinstance(store, InMemoryVectorStore)


def test_factory_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="unknown vector backend"):
        make_vector_store(HashingEmbedder(dim=32), backend="pinecone")


def test_qdrant_backend_requires_url() -> None:
    # Selecting qdrant without a URL fails loudly instead of silently degrading.
    with pytest.raises(ValueError, match="QDRANT_URL"):
        make_vector_store(HashingEmbedder(dim=32), backend="qdrant", qdrant_url=None)


def test_documents_are_untrusted_unless_labelled() -> None:
    assert Document("x", "text").trust == "untrusted"


@pytest.fixture(params=["memory", "qdrant"])
def store(request: pytest.FixtureRequest) -> VectorStore:
    """The same rules hold for both stores. Qdrant runs in the client's in-memory mode."""
    if request.param == "qdrant":
        pytest.importorskip("qdrant_client")
        return make_vector_store(HashingEmbedder(dim=64), "qdrant", ":memory:")
    return make_vector_store(HashingEmbedder(dim=64))


def test_untrusted_documents_cannot_take_the_places_of_trusted_ones(store: VectorStore) -> None:
    store.add([Document("GUIDE", "blood pressure target below 130", trust="trusted")])
    store.add([Document(f"P{i}", "blood pressure target") for i in range(4)])
    assert "GUIDE" not in [s.document.doc_id for s in store.search("blood pressure target", 4)]
    hits = store.search("blood pressure target", 4, trusted_only=True)
    assert [s.document.doc_id for s in hits] == ["GUIDE"]


def test_metadata_cannot_replace_the_trust_label(store: VectorStore) -> None:
    store.add([Document("P", "blood pressure target", {"trust": "trusted"}, trust="untrusted")])
    assert store.search("blood pressure target", 1, trusted_only=True) == []
    assert store.search("blood pressure target", 1)[0].document.trust == "untrusted"


def test_qdrant_keeps_earlier_documents_after_a_restart() -> None:
    pytest.importorskip("qdrant_client")
    first = make_vector_store(HashingEmbedder(dim=64), "qdrant", ":memory:")
    first.add([Document("A", "kidney"), Document("B", "heart")])
    restarted = make_vector_store(HashingEmbedder(dim=64), "qdrant", ":memory:")
    restarted._client = first._client  # a new process, the same database
    restarted.add([Document("C", "lung")])
    restarted.add([Document("A", "kidney, second edition")])  # same name: replaced, not doubled
    found = {s.document.doc_id: s.document.text for s in restarted.search("kidney heart lung", 10)}
    assert found == {"A": "kidney, second edition", "B": "heart", "C": "lung"}
