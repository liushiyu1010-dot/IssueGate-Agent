from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import logging
import math
import os
import re
import sys
import threading
from collections import OrderedDict
from typing import Protocol

from issuegate.runtime import configure_model_cache

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1024


class EmbeddingProvider(Protocol):
    name: str
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one normalized vector per input text, in order."""


_TOKEN_RE = re.compile(r"[a-z0-9_]+|[一-鿿]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return vector
    return [x / norm for x in vector]


class HashEmbeddingProvider:
    """Deterministic, lexical-only projection.

    Not a semantic model: it maps tokens to signed feature-hash buckets so that
    texts sharing vocabulary get correlated (unit) vectors. It exists as an
    offline/dev fallback so the vector code path stays exercisable without the
    multi-GB BGE-M3 dependency. Semantic quality requires BgeM3EmbeddingProvider.
    """

    name = "hash-lexical"
    dim = EMBEDDING_DIM
    is_ready = True
    status = "ready"

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _tokens(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return normalize(vector)


class BgeM3EmbeddingProvider:
    """Lazy-loaded BAAI/bge-m3 via sentence-transformers.

    Loading is lazy and can be started by ``warmup()``; the encode call runs in
    a worker thread to avoid blocking the event loop.
    """

    name = "bge-m3"
    dim = EMBEDDING_DIM

    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 32, query_cache_size: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_cache_size = max(0, int(query_cache_size))
        self._model: object | None = None
        self._model_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._query_cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._query_cache_lock = threading.Lock()
        self._status = "not_ready"
        self._warmup_task: asyncio.Task[None] | None = None
        self._warmup_lock = threading.Lock()

    @property
    def status(self) -> str:
        return self._status

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._status == "ready"

    def _load(self) -> object:
        with self._model_lock:
            if self._model is None:
                self._status = "loading"
                try:
                    configure_model_cache()
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name)
                    # Loading weights is only part of first-use initialization.
                    # ``warmup``/``embed`` marks the provider ready after the
                    # first real encode succeeds, so retrieval never assumes
                    # an unloaded tokenizer/backend is usable.
                    self._status = "loading"
                except Exception:
                    self._status = "failed"
                    exc = sys.exc_info()[1]
                    if not (isinstance(exc, RuntimeError) and "interpreter shutdown" in str(exc).lower()):
                        logger.exception("Failed to load embedding model %s", self.model_name)
                    raise
            return self._model

    async def warmup(self) -> None:
        """Load weights and run a tiny encode before advertising readiness."""
        try:
            model = await asyncio.to_thread(self._load)
            await asyncio.to_thread(self._encode, model, ["IssueGate semantic retrieval warmup"])
            self._status = "ready"
        except RuntimeError as exc:
            self._status = "failed"
            # A test runner or host process can close its default executor
            # while a best-effort background warmup is being cancelled. This
            # is not an actionable model-load failure and should not emit a
            # misleading traceback during interpreter shutdown.
            if "interpreter shutdown" not in str(exc).lower():
                logger.exception("Failed to warm up embedding model %s", self.model_name)
            return
        except Exception:
            # Retrieval remains available through BM25 after a failed download.
            self._status = "failed"
            logger.exception("Failed to warm up embedding model %s", self.model_name)
            return

    def start_background_warmup(self) -> asyncio.Task[None] | None:
        """Schedule one model load per provider/event loop."""
        if self.is_ready or self.status == "failed":
            return self._warmup_task
        with self._warmup_lock:
            if self._warmup_task is None or self._warmup_task.done():
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    # Callers outside an async server can still use lazy embed().
                    self._warmup_task = None
                else:
                    self._warmup_task = asyncio.create_task(self.warmup())
            return self._warmup_task

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = await asyncio.to_thread(self._load)
        try:
            matrix = await asyncio.to_thread(self._encode, model, texts)
            self._status = "ready"
        except Exception:
            self._status = "failed"
            raise
        return [row.tolist() for row in matrix]

    async def embed_query(self, text: str) -> tuple[list[float], bool]:
        """Embed one retrieval query, reusing a bounded process-local vector cache."""
        cache_key = hashlib.sha256(f"{self.model_name}\0{text}".encode("utf-8")).hexdigest()
        if self.query_cache_size:
            with self._query_cache_lock:
                cached = self._query_cache.get(cache_key)
                if cached is not None:
                    self._query_cache.move_to_end(cache_key)
                    return list(cached), True

        vector = (await self.embed([text]))[0]
        if not self.query_cache_size:
            return vector, False
        with self._query_cache_lock:
            # Another analysis may have encoded the same query concurrently.
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return list(cached), True
            self._query_cache[cache_key] = tuple(vector)
            while len(self._query_cache) > self.query_cache_size:
                self._query_cache.popitem(last=False)
        return vector, False

    def _encode(self, model: object, texts: list[str]):
        # SentenceTransformer model instances are not guaranteed to support
        # concurrent encode calls safely, and parallel batches can exhaust RAM.
        with self._encode_lock:
            return model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )


_PROVIDER_CACHE: dict[str, EmbeddingProvider] = {}
_PROVIDER_CACHE_LOCK = threading.Lock()


def get_embedding_provider() -> EmbeddingProvider | None:
    """Resolve the embedding provider from ISSUEGATE_EMBEDDING.

    Values: "local" (default, BGE-M3), "hash" (lexical fallback), "none" (BM25
    only). "remote" is reserved for a future OpenAI-compatible provider.
    """
    mode = os.getenv("ISSUEGATE_EMBEDDING", "local").strip().lower()
    if mode in {"none", "off", "disabled", "bm25"}:
        return None
    if mode == "remote":
        raise NotImplementedError("remote embedding provider is reserved for a future version")
    configure_model_cache()
    with _PROVIDER_CACHE_LOCK:
        cached = _PROVIDER_CACHE.get(mode)
        if cached is not None:
            return cached
        if mode == "hash":
            provider: EmbeddingProvider = HashEmbeddingProvider()
        else:
            # "local" (default): BGE-M3 with graceful degradation to the lexical
            # hash fallback when the heavy dependency is not installed.
            # ``find_spec`` avoids importing torch/sentence-transformers during
            # FastAPI startup. The heavy import remains inside the background
            # worker in BgeM3EmbeddingProvider._load().
            installed = "sentence_transformers" in sys.modules or importlib.util.find_spec("sentence_transformers") is not None
            if not installed:
                logger.warning(
                    "BAAI/bge-m3 unavailable (sentence-transformers not installed); "
                    "falling back to lexical hash embedding. Semantic retrieval is degraded."
                )
                provider = HashEmbeddingProvider()
            else:
                provider = BgeM3EmbeddingProvider()
        _PROVIDER_CACHE[mode] = provider
        return provider
