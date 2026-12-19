from __future__ import annotations

from datetime import datetime
import asyncio
import logging
import time

from issuegate.chunking import Chunk, chunk_text
from issuegate.domain import Evidence, Issue
from issuegate.embedding import EmbeddingProvider
from issuegate.store import EvidenceStore
from issuegate.vectorstore import VectorHit, VectorItem, VectorStore

logger = logging.getLogger(__name__)


def _source_type_for(kind: str) -> str:
    return {
        "issue": "issue",
        "current_issue": "issue",
        "document": "docs",
        "code": "code",
        "discussion": "discussion",
        "repository": "docs",
    }.get(kind, "docs")


def _language_for(path: str | None) -> str | None:
    if not path:
        return None
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return {"py": "python", "js": "javascript", "ts": "typescript", "go": "go", "rs": "rust"}.get(suffix)


class HybridRetriever:
    """BM25 + Vector fusion with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        store: EvidenceStore,
        vector: VectorStore,
        embedder: EmbeddingProvider | None,
        *,
        rrf_k: int = 60,
        min_vector_score: float = 0.35,
        top_k: int = 5,
        bm25_k: int = 20,
        vector_k: int = 20,
        max_sync_chunks: int = 8,
    ):
        self.store = store
        self.vector = vector
        self.embedder = embedder
        # Keep a single retrieval strategy for the lifetime of this analysis.
        # A model that finishes loading mid-analysis is used by the next one.
        self.semantic_enabled = (
            embedder is not None and bool(getattr(embedder, "is_ready", True))
        )
        self.semantic_query_count = 0
        self.vector_hit_count = 0
        self.semantic_embedding_ms = 0
        self.vector_search_ms = 0
        self.semantic_query_cache_hits = 0
        self.last_search_method = "none"
        self.rrf_k = rrf_k
        self.min_vector_score = min_vector_score
        self.top_k = top_k
        self.bm25_k = bm25_k
        self.vector_k = vector_k
        self.max_sync_chunks = max(1, max_sync_chunks)
        self._pending_hashes: set[str] = set()
        self._background_index_tasks: set[asyncio.Task[None]] = set()

    # ---- indexing ----

    def _chunk_evidence(self, item: Evidence) -> list[Chunk]:
        source_type = _source_type_for(item.kind)
        issue_number = None
        if item.kind in {"issue", "current_issue", "discussion"}:
            import re

            match = re.search(r"(?:issue-|/issues/)(\d+)", f"{item.id} {item.url}")
            issue_number = int(match.group(1)) if match else None
        return chunk_text(
            item.excerpt or item.title,
            source_type,  # type: ignore[arg-type]
            repository=item.repository,
            path=item.path,
            commit_sha=item.commit_sha,
            issue_number=issue_number,
            url=str(item.url),
            created_at=item.created_at,
            language=_language_for(item.path),
        )

    async def index_evidence(self, items: list[Evidence]) -> None:
        """Chunk + (dedup) embed + store each evidence for hybrid retrieval.

        Also upserts each Evidence into the FTS store so that vector hits can be
        hydrated back into Evidence via the shared evidence id.
        """
        candidates: list[tuple[Chunk, VectorItem]] = []
        for item in items:
            self.store.upsert(item)
            for chunk in self._chunk_evidence(item):
                self.store.upsert_chunk(chunk)
                candidates.append(
                    (
                        chunk,
                        VectorItem(
                            chunk_id=chunk.id,
                            repository=item.repository,
                            kind=item.kind,
                            evidence_id=item.id,
                            content_hash=chunk.content_hash,
                            vector=[],
                            created_at=item.created_at,
                        ),
                    )
                )
        if not candidates:
            return
        existing = self.vector.contains({vi.content_hash for _, vi in candidates})
        fresh = [(chunk, vi) for chunk, vi in candidates if vi.content_hash not in existing]
        if not fresh or not self.semantic_enabled:
            return
        if len(fresh) > self.max_sync_chunks:
            # A first repository-wide document index can contain dozens of
            # chunks. Keep the current analysis responsive with BM25 while the
            # vector index is built in the background for subsequent analyses.
            deferred = [item for item in fresh if item[1].content_hash not in self._pending_hashes]
            self._pending_hashes.update(item[1].content_hash for item in deferred)
            self.semantic_enabled = False
            if deferred:
                task = asyncio.create_task(self._index_vectors(deferred))
                self._background_index_tasks.add(task)
                task.add_done_callback(self._background_index_tasks.discard)
            return
        await self._index_vectors(fresh)

    async def _index_vectors(self, fresh: list[tuple[Chunk, VectorItem]]) -> None:
        if self.embedder is None:
            return
        hashes = {vi.content_hash for _, vi in fresh}
        try:
            vectors = await self.embedder.embed([chunk.text for chunk, _ in fresh])
            for (_, vi), vector in zip(fresh, vectors):
                vi.vector = vector
            self.vector.add([vi for _, vi in fresh])
        except Exception:
            logger.exception("Background vector indexing failed; BM25 remains available")
        finally:
            self._pending_hashes.difference_update(hashes)

    # ---- retrieval ----

    async def _bm25(self, repository: str, query: str, kind: str | None, cutoff: datetime | None) -> tuple[list[str], dict[str, Evidence]]:
        evidence = self.store.search(repository, query, kind=kind, cutoff=cutoff, limit=self.bm25_k)
        return [item.id for item in evidence], {item.id: item for item in evidence}

    async def _vector(self, repository: str, query: str, kind: str | None, cutoff: datetime | None) -> tuple[list[str], dict[str, float]]:
        if self.embedder is None or not self.semantic_enabled:
            return [], {}
        embedding_started = time.perf_counter()
        embed_query = getattr(self.embedder, "embed_query", None)
        if callable(embed_query):
            query_vec, cache_hit = await embed_query(query)
            if cache_hit:
                self.semantic_query_cache_hits += 1
        else:
            query_vec = (await self.embedder.embed([query]))[0]
        self.semantic_embedding_ms += max(0, int((time.perf_counter() - embedding_started) * 1000))
        vector_started = time.perf_counter()
        hits = self.vector.search(query_vec, repository=repository, kind=kind, cutoff=cutoff, k=self.vector_k)
        self.vector_search_ms += max(0, int((time.perf_counter() - vector_started) * 1000))
        self.semantic_query_count += 1
        self.vector_hit_count += len(hits)
        ordered: list[str] = []
        scores: dict[str, float] = {}
        for hit in hits:
            if hit.score < self.min_vector_score:
                continue
            if hit.evidence_id not in scores:
                ordered.append(hit.evidence_id)
            scores[hit.evidence_id] = max(scores.get(hit.evidence_id, hit.score), hit.score)
        return ordered, scores

    @staticmethod
    def _rrf(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
        scores: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, item_id in enumerate(ranked):
                scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)
        return scores

    async def search(
        self,
        *,
        issue: Issue,
        query: str,
        kind: str | None = None,
        methods: tuple[str, ...] = ("hybrid",),
        k: int = 5,
        cutoff: datetime | None = None,
    ) -> list[Evidence]:
        cutoff = cutoff if cutoff is not None else issue.created_at
        repository = issue.repository
        use_bm25 = "bm25" in methods or "hybrid" in methods
        use_vector = (
            ("vector" in methods or "hybrid" in methods)
            and self.semantic_enabled
        )

        bm25_ids, bm25_map = await self._bm25(repository, query, kind, cutoff) if use_bm25 else ([], {})
        vector_ids, vector_scores = await self._vector(repository, query, kind, cutoff) if use_vector else ([], {})

        if use_bm25 and use_vector:
            fused = self._rrf([bm25_ids, vector_ids], k=self.rrf_k)
            ordered_ids = [item_id for item_id, _ in sorted(fused.items(), key=lambda kv: -kv[1])[:k]]
            method_label = "hybrid"
        elif use_vector:
            ordered_ids = vector_ids[:k]
            method_label = "vector"
        elif use_bm25:
            ordered_ids = bm25_ids[:k]
            method_label = "bm25"
        else:
            ordered_ids = []
            method_label = "none"
        self.last_search_method = method_label

        result: list[Evidence] = []
        for evidence_id in ordered_ids:
            evidence = bm25_map.get(evidence_id) or self.store.get_evidence(repository, evidence_id)
            if evidence is None:
                continue
            evidence = evidence.model_copy(deep=True)
            if evidence_id in vector_scores:
                evidence.similarity_score = round(vector_scores[evidence_id], 6)
                evidence.retrieval_method = method_label
                evidence.embedding_model = getattr(self.embedder, "name", None)
            else:
                evidence.retrieval_method = "bm25"
            result.append(evidence)
        return result
