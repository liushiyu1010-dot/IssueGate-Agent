from datetime import datetime, timezone

import pytest

from issuegate.domain import Evidence, Issue
from issuegate.embedding import HashEmbeddingProvider
from issuegate.retrieval import HybridRetriever
from issuegate.store import EvidenceStore
from issuegate.vectorstore import NumpyVectorStore


def _issue():
    return Issue(
        owner="acme",
        repo="demo",
        number=1,
        title="CSV export crashes",
        body="export csv TypeError",
        url="https://github.com/acme/demo/issues/1",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _evidence(id_, kind, title, excerpt, repo="acme/demo"):
    return Evidence(
        id=id_,
        kind=kind,
        title=title,
        excerpt=excerpt,
        url=f"https://github.com/acme/demo/issues/{id_.split('-')[-1]}",
        repository=repo,
        created_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )


@pytest.fixture
def retriever(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    vector = NumpyVectorStore()
    embedder = HashEmbeddingProvider()
    return HybridRetriever(store, vector, embedder)


async def test_hybrid_search_returns_most_relevant_first(retriever):
    await retriever.index_evidence([
        _evidence("issue-3", "issue", "CSV export crashes with TypeError", "Version 1.2 on Windows. TypeError stack trace"),
        _evidence("issue-5", "issue", "PDF export is slow", "PDF generation takes over one minute"),
    ])
    results = await retriever.search(issue=_issue(), query="CSV export TypeError crash", k=5)
    assert results
    assert results[0].id == "issue-3"
    assert results[0].retrieval_method is not None


async def test_bm25_only_uses_fts(retriever):
    await retriever.index_evidence([
        _evidence("issue-3", "issue", "CSV export crashes", "export TypeError"),
    ])
    results = await retriever.search(issue=_issue(), query="export", methods=("bm25",), k=5)
    assert results
    assert all(item.retrieval_method == "bm25" for item in results)


async def test_vector_only_sets_similarity_score(retriever):
    await retriever.index_evidence([
        _evidence("issue-3", "issue", "CSV export crashes", "export TypeError"),
        _evidence("issue-5", "issue", "PDF export is slow", "slow PDF"),
    ])
    results = await retriever.search(issue=_issue(), query="CSV export TypeError", methods=("vector",), k=5)
    assert results
    assert results[0].similarity_score is not None
    assert results[0].retrieval_method == "vector"


def test_rrf_fuses_rankings():
    fused = HybridRetriever._rrf([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert max(fused, key=fused.get) == "b"


async def test_index_evidence_skips_unchanged_chunks(tmp_path):
    class CountingEmbedder:
        name = "counting"
        dim = 1024

        def __init__(self):
            self.calls = 0

        async def embed(self, texts):
            self.calls += 1
            return await HashEmbeddingProvider().embed(texts)

    store = EvidenceStore(tmp_path / "index.db")
    vector = NumpyVectorStore()
    embedder = CountingEmbedder()
    retriever = HybridRetriever(store, vector, embedder)

    evidence = [_evidence("issue-3", "issue", "CSV export crash", "CSV export TypeError")]
    await retriever.index_evidence(evidence)
    first_calls = embedder.calls
    await retriever.index_evidence(evidence)

    assert embedder.calls == first_calls


async def test_search_without_embedder_degrades_to_bm25(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    vector = NumpyVectorStore()
    retriever = HybridRetriever(store, vector, None)
    await retriever.index_evidence([
        _evidence("issue-3", "issue", "CSV export crashes", "export TypeError"),
    ])
    results = await retriever.search(issue=_issue(), query="export", k=5)
    assert results
    assert results[0].retrieval_method == "bm25"


async def test_unready_embedder_skips_indexing_and_search_embedding(tmp_path):
    class UnreadyEmbedder:
        name = "bge-m3"
        dim = 1024
        is_ready = False

        async def embed(self, texts):
            raise AssertionError("unready embedder must not be called")

    store = EvidenceStore(tmp_path / "index.db")
    vector = NumpyVectorStore()
    retriever = HybridRetriever(store, vector, UnreadyEmbedder())
    await retriever.index_evidence([_evidence("issue-3", "issue", "CSV export crashes", "export TypeError")])
    results = await retriever.search(issue=_issue(), query="export", k=5)
    assert results
    assert results[0].retrieval_method == "bm25"


async def test_ready_embedder_restores_vector_search(tmp_path):
    class ReadyEmbedder(HashEmbeddingProvider):
        is_ready = True

    store = EvidenceStore(tmp_path / "index.db")
    vector = NumpyVectorStore()
    retriever = HybridRetriever(store, vector, ReadyEmbedder())
    await retriever.index_evidence([_evidence("issue-3", "issue", "CSV export crashes", "export TypeError")])
    results = await retriever.search(issue=_issue(), query="export", methods=("hybrid",), k=5)
    assert results
    assert results[0].embedding_model == "hash-lexical"


async def test_unready_embedder_uses_bm25_without_embedding(tmp_path):
    class UnreadyEmbedder:
        name = "bge-m3"
        is_ready = False
        async def embed(self, texts):
            raise AssertionError("unready embedder must not be called")
    store = EvidenceStore(tmp_path / "index.db")
    retriever = HybridRetriever(store, NumpyVectorStore(), UnreadyEmbedder())
    await retriever.index_evidence([_evidence("issue-3", "issue", "CSV export crashes", "export TypeError")])
    results = await retriever.search(issue=_issue(), query="export", k=5)
    assert results and results[0].retrieval_method == "bm25"


async def test_retrieval_mode_is_fixed_for_one_analysis(tmp_path):
    class ChangingEmbedder:
        name = "bge-m3"
        is_ready = False
        async def embed(self, texts):
            return await HashEmbeddingProvider().embed(texts)
    embedder = ChangingEmbedder()
    store = EvidenceStore(tmp_path / "index.db")
    vector = NumpyVectorStore()
    first_analysis = HybridRetriever(store, vector, embedder)
    embedder.is_ready = True
    await first_analysis.index_evidence([_evidence("issue-3", "issue", "CSV export crashes", "export TypeError")])
    first_results = await first_analysis.search(issue=_issue(), query="export", k=5)
    assert first_results[0].retrieval_method == "bm25"

    next_analysis = HybridRetriever(store, vector, embedder)
    assert next_analysis.semantic_enabled


async def test_large_first_index_is_deferred_to_background_and_returns_bm25(tmp_path):
    class SlowEmbedder:
        name = "bge-m3"
        is_ready = True
        def __init__(self):
            self.calls = 0
        async def embed(self, texts):
            self.calls += 1
            await asyncio.sleep(0)
            return await HashEmbeddingProvider().embed(texts)
    import asyncio
    embedder = SlowEmbedder()
    store = EvidenceStore(tmp_path / "index.db")
    retriever = HybridRetriever(store, NumpyVectorStore(), embedder, max_sync_chunks=2)
    items = [_evidence(f"issue-{i}", "issue", f"CSV export crash {i}", "export TypeError") for i in range(4)]
    await retriever.index_evidence(items)
    assert embedder.calls == 0
    results = await retriever.search(issue=_issue(), query="export", k=5)
    assert results and all(item.retrieval_method == "bm25" for item in results)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert embedder.calls == 1
