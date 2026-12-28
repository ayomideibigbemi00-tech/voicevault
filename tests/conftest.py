"""Shared test fixtures for VoiceVault."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from voicevault.analyzer import AnalysisResult, extractive_fallback_analyze
from voicevault.config import Settings
from voicevault.db import Database
from voicevault.main import create_app
from voicevault.rag import Embedder, VaultRAG
from voicevault.service import VoiceVaultService
from voicevault.transcriber import TranscriptResult, TranscriptSegment


class FakeTranscriber:
    def __init__(self, segments: list[TranscriptSegment] | None = None) -> None:
        self._segments = segments or [
            TranscriptSegment(
                0.0, 6.2, "Today we cover backpropagation and the chain rule.", "Speaker 1"
            ),
            TranscriptSegment(
                6.5, 13.0, "Gradients flow backward from the loss to each weight.", "Speaker 1"
            ),
            TranscriptSegment(
                16.0, 22.4, "Remember to submit assignment three before Friday.", "Speaker 2"
            ),
        ]

    def is_available(self) -> bool:
        return True

    def backend_name(self) -> str:
        return "FakeTranscriber"

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        return TranscriptResult(
            language="en",
            duration_sec=22.4,
            segments=self._segments,
        )


class FakeAnalyzer:
    async def analyze(
        self, *, title: str, mode: str, segments: list[TranscriptSegment]
    ) -> AnalysisResult:
        return extractive_fallback_analyze(title, mode, segments)


class FakeEmbedder(Embedder):
    """Deterministic bag-of-keywords 4D embedder for offline RRF testing."""

    def __init__(self) -> None:
        pass

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            low = t.lower()
            vec = [
                1.0
                if any(w in low for w in ("backprop", "gradient", "chain", "weight", "derivative"))
                else 0.05,
                1.0
                if any(w in low for w in ("assignment", "submit", "friday", "deadline", "homework"))
                else 0.05,
                1.0
                if any(w in low for w in ("federated", "privacy", "differential", "school"))
                else 0.05,
                1.0 if any(w in low for w in ("onnx", "quantization", "edge", "latency")) else 0.05,
            ]
            out.append(vec)
        return out


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings.from_env(data_dir=tmp_path)


@pytest.fixture
def test_client(tmp_settings: Settings) -> TestClient:
    db = Database(tmp_settings.db_path)
    rag = VaultRAG(tmp_settings, db, embedder=FakeEmbedder())
    svc = VoiceVaultService(
        tmp_settings,
        db=db,
        transcriber=FakeTranscriber(),
        analyzer=FakeAnalyzer(),  # type: ignore[arg-type]
        rag=rag,
    )
    app = create_app(settings=tmp_settings, service=svc)
    return TestClient(app)
