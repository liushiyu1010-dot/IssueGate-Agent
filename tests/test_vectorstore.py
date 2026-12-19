import math
from datetime import datetime, timezone

import pytest

from issuegate.vectorstore import (
    NumpyVectorStore,
    SqliteVecStore,
    VectorItem,
    get_vector_store,
)

DIM = 1024


def _onehot(index: int) -> list[float]:
    vector = [0.0] * DIM
    vector[index] = 1.0
    return vector


def _item(chunk_id, repo, kind, evidence_id, vector, *, hash_=None, created_at=None):
    return VectorItem(
        chunk_id=chunk_id,
        repository=repo,
        kind=kind,
        evidence_id=evidence_id,
        content_hash=hash_ or chunk_id,
        vector=vector,
        created_at=created_at,
    )


@pytest.fixture(params=["sqlite", "numpy"])
def store(request, tmp_path):
    if request.param == "sqlite":
        return SqliteVecStore(str(tmp_path / "vec.db"))
    return NumpyVectorStore()


def test_add_and_search_nearest(store):
    store.add([
        _item("c0", "a/b", "code", "e0", _onehot(0)),
        _item("c1", "a/b", "code", "e1", _onehot(1)),
        _item("c2", "a/b", "code", "e2", _onehot(2)),
    ])
    hits = store.search(_onehot(0), repository="a/b", k=3)
    assert len(hits) == 3
    assert hits[0].chunk_id == "c0"
    assert hits[0].evidence_id == "e0"
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)


def test_search_filters_repository(store):
    store.add([
        _item("c0", "a/b", "code", "e0", _onehot(0)),
        _item("c1", "x/y", "code", "e1", _onehot(0)),
    ])
    hits = store.search(_onehot(0), repository="a/b", k=10)
    assert [hit.chunk_id for hit in hits] == ["c0"]


def test_search_filters_kind(store):
    store.add([
        _item("c0", "a/b", "code", "e0", _onehot(0)),
        _item("c1", "a/b", "doc", "e1", _onehot(0)),
    ])
    hits = store.search(_onehot(0), repository="a/b", kind="doc", k=10)
    assert [hit.chunk_id for hit in hits] == ["c1"]


def test_contains_returns_present_hashes(store):
    store.add([
        _item("c0", "a/b", "code", "e0", _onehot(0), hash_="h0"),
        _item("c1", "a/b", "code", "e1", _onehot(1), hash_="h1"),
    ])
    assert store.contains({"h0", "h9"}) == {"h0"}


def test_search_respects_cutoff(store):
    old = datetime(2025, 1, 1, tzinfo=timezone.utc)
    future = datetime(2027, 1, 1, tzinfo=timezone.utc)
    cutoff = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store.add([
        _item("c0", "a/b", "code", "e0", _onehot(0), created_at=old),
        _item("c1", "a/b", "code", "e1", _onehot(0), created_at=future),
    ])
    hits = store.search(_onehot(0), repository="a/b", cutoff=cutoff, k=10)
    assert [hit.chunk_id for hit in hits] == ["c0"]


def test_smoke_test(store):
    assert store.smoke_test() is True


def test_get_vector_store_prefers_sqlite(tmp_path):
    chosen = get_vector_store(str(tmp_path / "v.db"))
    assert isinstance(chosen, SqliteVecStore)


def test_cosine_from_l2_conversion():
    from issuegate.vectorstore import _cosine_from_l2

    assert _cosine_from_l2(0.0) == pytest.approx(1.0)          # identical
    assert _cosine_from_l2(math.sqrt(2)) == pytest.approx(0.0)  # orthogonal unit vectors
    assert _cosine_from_l2(2.0) == pytest.approx(-1.0)         # opposite unit vectors
