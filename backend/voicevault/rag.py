"""Cross-recording Hybrid RAG (SQLite FTS5 BM25 + Local Cosine Embeddings via RRF)."""

from __future__ import annotations

import logging
import math
from typing import Any

import httpx

from .analyzer import call_llm_text, format_timestamp
from .config import Settings
from .db import LOCAL_USER_ID, Database

log = logging.getLogger(__name__)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    fts_hits: list[dict[str, Any]],
    vec_hits: list[dict[str, Any]],
    *,
    k: int = 60,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Fuse keyword (FTS5) and semantic (cosine) rankings with Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    items: dict[int, dict[str, Any]] = {}

    for rank, hit in enumerate(fts_hits, start=1):
        sid = int(hit["segment_id"])
        scores[sid] = scores.get(sid, 0.0) + 1.0 / (k + rank)
        items.setdefault(sid, hit)

    for rank, hit in enumerate(vec_hits, start=1):
        sid = int(hit["segment_id"])
        scores[sid] = scores.get(sid, 0.0) + 1.0 / (k + rank)
        items.setdefault(sid, hit)

    ranked_ids = sorted(scores, key=lambda sid: scores[sid], reverse=True)[:limit]
    results: list[dict[str, Any]] = []
    for sid in ranked_ids:
        entry = dict(items[sid])
        entry["rrf_score"] = round(scores[sid], 5)
        entry.pop("vector", None)
        entry.pop("rank", None)
        results.append(entry)
    return results


class Embedder:
    """Local Ollama embedding client with graceful degradation when unavailable."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{self.settings.ollama_url}/api/embed",
                    json={"model": self.settings.embed_model, "input": texts},
                )
            if resp.status_code == 200:
                embs = resp.json().get("embeddings")
                if isinstance(embs, list) and len(embs) == len(texts):
                    return embs
        except Exception as exc:
            log.info("Local embeddings unavailable (%s); falling back to FTS5", exc)
        return None


class VaultRAG:
    """Per-user Hybrid search and timestamp-cited Q&A across recordings."""

    def __init__(self, settings: Settings, db: Database, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.db = db
        self.embedder = embedder or Embedder(settings)

    async def index_segments(
        self,
        recording_id: str,
        segment_ids: list[int],
        texts: list[str],
    ) -> int:
        if not segment_ids:
            return 0
        vectors = await self.embedder.embed_texts(texts)
        if not vectors:
            return 0
        pairs = list(zip(segment_ids, vectors, strict=False))
        self.db.save_embeddings(
            recording_id=recording_id,
            model=self.settings.embed_model,
            items=pairs,
        )
        return len(pairs)

    async def retrieve(
        self,
        query: str,
        *,
        user_id: str = LOCAL_USER_ID,
        recording_id: str | None = None,
        limit: int = 6,
    ) -> tuple[list[dict[str, Any]], str]:
        fts_hits = self.db.search_fts(
            query, user_id=user_id, recording_id=recording_id, limit=limit * 2
        )

        vec_hits: list[dict[str, Any]] = []
        stored = self.db.load_embeddings(user_id=user_id, recording_id=recording_id)
        if stored:
            q_vecs = await self.embedder.embed_texts([query])
            if q_vecs and q_vecs[0]:
                q_vec = q_vecs[0]
                scored = [(cosine_similarity(q_vec, row["vector"]), row) for row in stored]
                scored.sort(key=lambda pair: pair[0], reverse=True)
                vec_hits = [row for sim, row in scored[: limit * 2] if sim > 0.15]

        mode = "hybrid_rrf" if vec_hits else "fts5_only"
        fused = reciprocal_rank_fusion(fts_hits, vec_hits, limit=limit)
        return fused, mode

    async def ask(
        self,
        question: str,
        *,
        user_id: str = LOCAL_USER_ID,
        recording_id: str | None = None,
        limit: int = 6,
    ) -> dict[str, Any]:
        citations, retrieval_mode = await self.retrieve(
            question, user_id=user_id, recording_id=recording_id, limit=limit
        )
        if not citations:
            return {
                "answer": "I couldn't find any matching transcript segments in your vault for that question.",
                "citations": [],
                "retrieval_mode": retrieval_mode,
                "provider": "none",
            }

        context_lines = [
            f"[{i}] ({c['recording_title']} @ {format_timestamp(c['start_sec'])}) {c['text']}"
            for i, c in enumerate(citations, start=1)
        ]
        prompt = (
            "You are VoiceVault, a study and meeting assistant.\n"
            "Answer the user's question strictly using the cited transcript excerpts below. "
            "Reference citations like [1], [2]. If the excerpts don't contain the answer, say so clearly.\n\n"
            f"EXCERPTS:\n{chr(10).join(context_lines)}\n\n"
            f"QUESTION: {question}\nANSWER:"
        )

        answer, provider = await call_llm_text(self.settings, prompt, json_mode=False)
        if answer:
            return {
                "answer": answer,
                "citations": citations,
                "retrieval_mode": retrieval_mode,
                "provider": provider,
            }

        top = citations[:3]
        bullets = [
            f"- **{c['recording_title']} ({format_timestamp(c['start_sec'])})**: {c['text']}"
            for c in top
        ]
        return {
            "answer": "Most relevant transcript excerpts from your vault:\n" + "\n".join(bullets),
            "citations": citations,
            "retrieval_mode": retrieval_mode,
            "provider": "extractive_fallback",
        }
