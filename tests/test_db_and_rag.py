"""Tests for SQLite WAL/FTS5 persistence and Hybrid RRF RAG."""

from __future__ import annotations

import asyncio

from conftest import FakeEmbedder
from voicevault.config import Settings
from voicevault.db import Database
from voicevault.rag import VaultRAG, cosine_similarity, reciprocal_rank_fusion


def test_cosine_and_rrf_fusion() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    fts = [{"segment_id": 1, "text": "a"}, {"segment_id": 2, "text": "b"}]
    vec = [{"segment_id": 2, "text": "b"}, {"segment_id": 3, "text": "c"}]
    fused = reciprocal_rank_fusion(fts, vec, limit=3)
    assert fused[0]["segment_id"] == 2  # ranked high in both lists


def test_hybrid_rag_finds_semantic_match_without_exact_keyword(tmp_settings: Settings) -> None:
    db = Database(tmp_settings.db_path)
    seg_ids = db.create_recording(
        recording_id="rec1",
        title="ML Lecture 4",
        mode="lecture",
        filename="lec4.wav",
        mime_type="audio/wav",
        audio_path=str(tmp_settings.audio_dir / "rec1.wav"),
        duration_sec=30.0,
        language="en",
        summary="Backprop lecture",
        key_points=[],
        action_items=[],
        flashcards=[],
        segments=[
            {
                "start_sec": 0.0,
                "end_sec": 10.0,
                "speaker": "Speaker 1",
                "text": "We compute gradients using the chain rule.",
            },
            {
                "start_sec": 12.0,
                "end_sec": 20.0,
                "speaker": "Speaker 1",
                "text": "Submit homework before Friday.",
            },
        ],
    )
    rag = VaultRAG(tmp_settings, db, embedder=FakeEmbedder())
    count = asyncio.run(
        rag.index_segments(
            "rec1",
            seg_ids,
            [
                "We compute gradients using the chain rule.",
                "Submit homework before Friday.",
            ],
        )
    )
    assert count == 2

    # Query uses "derivative" (not in FTS text) -> semantic vector still retrieves segment 0
    hits, mode = asyncio.run(rag.retrieve("How do derivatives work?"))
    assert mode == "hybrid_rrf"
    assert len(hits) >= 1
    assert "chain rule" in hits[0]["text"]
