"""Tests for multi-user authentication and strict cross-user data isolation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from conftest import FakeAnalyzer, FakeEmbedder, FakeTranscriber
from fastapi.testclient import TestClient
from voicevault.config import Settings
from voicevault.db import Database
from voicevault.main import create_app
from voicevault.rag import VaultRAG
from voicevault.service import VoiceVaultService


def _make_auth_client(tmp_path: Path) -> TestClient:
    cfg = replace(Settings.from_env(data_dir=tmp_path), auth_required=True)
    db = Database(cfg.db_path)
    rag = VaultRAG(cfg, db, embedder=FakeEmbedder())
    svc = VoiceVaultService(
        cfg,
        db=db,
        transcriber=FakeTranscriber(),
        analyzer=FakeAnalyzer(),  # type: ignore[arg-type]
        rag=rag,
    )
    return TestClient(create_app(settings=cfg, service=svc))


def test_auth_required_and_strict_user_isolation(tmp_path: Path) -> None:
    client = _make_auth_client(tmp_path)

    # Unauthenticated access is blocked
    assert client.get("/api/recordings").status_code == 401

    # User A signs up and uploads a recording
    res_a = client.post(
        "/api/auth/signup",
        json={"name": "Ayomide", "email": "ayo@example.com", "password": "password123"},
    )
    assert res_a.status_code == 201
    token_a = res_a.json()["token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    up_a = client.post(
        "/api/recordings",
        headers=headers_a,
        data={"title": "Ayomide Secret Lecture", "mode": "lecture"},
        files={"file": ("lec.wav", b"RIFF0000WAVEfmt a", "audio/wav")},
    )
    assert up_a.status_code == 201
    rec_a_id = up_a.json()["recording"]["id"]

    # User B signs up -> cannot list, view, stream, search, or delete User A's recording
    res_b = client.post(
        "/api/auth/signup",
        json={"name": "Friend", "email": "friend@example.com", "password": "password456"},
    )
    assert res_b.status_code == 201
    token_b = res_b.json()["token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    assert client.get("/api/recordings", headers=headers_b).json()["recordings"] == []
    assert client.get(f"/api/recordings/{rec_a_id}", headers=headers_b).status_code == 404
    assert client.get(f"/api/recordings/{rec_a_id}/audio?token={token_b}").status_code == 404
    assert client.delete(f"/api/recordings/{rec_a_id}", headers=headers_b).status_code == 404

    rag_b = client.post(
        "/api/rag/ask",
        headers=headers_b,
        json={"question": "backpropagation"},
    )
    assert rag_b.status_code == 200
    assert rag_b.json()["citations"] == []

    # User A can stream audio with query token and log out cleanly
    assert client.get(f"/api/recordings/{rec_a_id}/audio?token={token_a}").status_code == 200
    assert client.post("/api/auth/logout", headers=headers_a).status_code == 200
    assert client.get("/api/recordings", headers=headers_a).status_code == 401
