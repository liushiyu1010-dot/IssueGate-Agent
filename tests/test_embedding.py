import asyncio
import math
import sys
import threading
from types import ModuleType

import numpy as np
import pytest

from issuegate import embedding
from issuegate.embedding import (
    EMBEDDING_DIM,
    BgeM3EmbeddingProvider,
    HashEmbeddingProvider,
    get_embedding_provider,
    normalize,
)


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b))


async def test_hash_embedding_is_deterministic_and_normalized():
    provider = HashEmbeddingProvider()
    first = await provider.embed(["hello world"])
    second = await provider.embed(["hello world"])
    assert first == second
    assert len(first[0]) == EMBEDDING_DIM
    assert abs(math.sqrt(sum(x * x for x in first[0])) - 1.0) < 1e-6


async def test_hash_embedding_ranks_lexically_similar_text_higher():
    provider = HashEmbeddingProvider()
    query = (await provider.embed(["CSV export crash TypeError"]))[0]
    similar = (await provider.embed(["CSV export fails with TypeError"]))[0]
    dissimilar = (await provider.embed(["configure SSO login"]))[0]
    assert _cos(query, similar) > _cos(query, dissimilar)


async def test_hash_embedding_empty_text_yields_zero_vector():
    provider = HashEmbeddingProvider()
    vector = (await provider.embed([""]))[0]
    assert vector == [0.0] * EMBEDDING_DIM


def test_normalize():
    assert normalize([3.0, 4.0]) == [0.6, 0.8]
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def test_factory_hash_and_none_modes(monkeypatch):
    monkeypatch.setenv("ISSUEGATE_EMBEDDING", "hash")
    assert isinstance(get_embedding_provider(), HashEmbeddingProvider)

    monkeypatch.setenv("ISSUEGATE_EMBEDDING", "none")
    assert get_embedding_provider() is None


def test_factory_reuses_provider_for_repeated_analyses(monkeypatch):
    monkeypatch.setenv("ISSUEGATE_EMBEDDING", "hash")

    first = get_embedding_provider()
    second = get_embedding_provider()

    assert first is second


def test_factory_local_mode_never_raises(monkeypatch):
    monkeypatch.setenv("ISSUEGATE_EMBEDDING", "local")
    provider = get_embedding_provider()
    # Resolves to BGE-M3 or the lexical hash fallback, never None and never raises.
    assert provider is not None
    assert hasattr(provider, "embed")


async def test_factory_local_mode_reuses_bge_model_across_analyses(monkeypatch):
    model_names = []
    encoded_batches = []

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            model_names.append(model_name)

        def encode(self, texts, **kwargs):
            encoded_batches.append(list(texts))
            return np.tile([0.6, 0.8], (len(texts), 1))

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    previous_cache = embedding._PROVIDER_CACHE
    previous_module = sys.modules.get("sentence_transformers")

    with monkeypatch.context() as patch:
        patch.setenv("ISSUEGATE_EMBEDDING", "local")
        patch.setitem(sys.modules, "sentence_transformers", fake_module)
        patch.setattr(embedding, "_PROVIDER_CACHE", {})

        first = get_embedding_provider()
        assert isinstance(first, BgeM3EmbeddingProvider)
        assert model_names == []  # Factory lookup must preserve lazy loading.
        first_vectors = await first.embed(["first issue"])

        second = get_embedding_provider()
        second_vectors = await second.embed(["next issue", "related issue"])

        assert second is first
        assert model_names == ["BAAI/bge-m3"]
        assert encoded_batches == [["first issue"], ["next issue", "related issue"]]
        assert first_vectors == [[0.6, 0.8]]
        assert second_vectors == [[0.6, 0.8], [0.6, 0.8]]

    assert embedding._PROVIDER_CACHE is previous_cache
    assert sys.modules.get("sentence_transformers") is previous_module


async def test_bge_concurrent_embeds_load_once_outside_event_loop(monkeypatch):
    loop = asyncio.get_running_loop()
    event_loop_thread = threading.get_ident()
    construction_started = asyncio.Event()
    all_loads_waiting = asyncio.Event()
    release_construction = threading.Event()
    constructor_threads = []
    encode_threads = []
    request_count = 4
    provider = BgeM3EmbeddingProvider()

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            constructor_threads.append(threading.get_ident())
            assert threading.get_ident() != event_loop_thread
            loop.call_soon_threadsafe(construction_started.set)
            assert release_construction.wait(timeout=5), "model load was never released"

        def encode(self, texts, **kwargs):
            encode_threads.append(threading.get_ident())
            return np.array([[float(text), 1.0] for text in texts])

    class ObservedLock:
        """Keep the real lock while reporting all concurrent acquisition attempts."""

        def __init__(self, lock):
            self.lock = lock
            self.counter_lock = threading.Lock()
            self.attempts = 0

        def __enter__(self):
            with self.counter_lock:
                self.attempts += 1
                if self.attempts == request_count:
                    loop.call_soon_threadsafe(all_loads_waiting.set)
            return self.lock.__enter__()

        def __exit__(self, *args):
            return self.lock.__exit__(*args)

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(provider, "_model_lock", ObservedLock(provider._model_lock))
    tasks = [asyncio.create_task(provider.embed([str(i)])) for i in range(request_count)]

    try:
        await asyncio.wait_for(construction_started.wait(), timeout=2)
        await asyncio.wait_for(all_loads_waiting.wait(), timeout=2)
        # The event loop remains responsive while all requests share a loading model.
        assert all(not task.done() for task in tasks)
    finally:
        release_construction.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)

    assert results == [[[float(i), 1.0]] for i in range(request_count)]
    assert len(constructor_threads) == 1
    assert constructor_threads[0] != event_loop_thread
    assert len(encode_threads) == request_count
    assert all(thread != event_loop_thread for thread in encode_threads)


async def test_bge_warmup_exposes_loading_and_ready_state(monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, texts, **kwargs):
            return np.tile([0.6, 0.8], (len(texts), 1))

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    provider = BgeM3EmbeddingProvider()

    assert provider.status in {"not_ready", "loading"}
    await provider.warmup()
    assert provider.status == "ready"
    assert provider.is_ready is True


async def test_bge_warmup_failure_is_recorded(monkeypatch):
    class FailingSentenceTransformer:
        def __init__(self, model_name):
            raise RuntimeError("offline")

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FailingSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    provider = BgeM3EmbeddingProvider()

    await provider.warmup()
    assert provider.status == "failed"
    assert provider.is_ready is False


async def test_bge_warmup_sets_ready_without_encoding(monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name
        def encode(self, texts, **kwargs):
            return np.tile([0.6, 0.8], (len(texts), 1))
    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    provider = BgeM3EmbeddingProvider()
    assert provider.status == "not_ready"
    await provider.warmup()
    assert provider.status == "ready"
    assert provider.is_ready


async def test_bge_warmup_failure_degrades(monkeypatch):
    class FailingSentenceTransformer:
        def __init__(self, model_name):
            raise RuntimeError("download failed")
    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FailingSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    provider = BgeM3EmbeddingProvider()
    await provider.warmup()
    assert provider.status == "failed"
    assert not provider.is_ready
