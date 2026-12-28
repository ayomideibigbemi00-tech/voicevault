"""End-to-end API tests for VoiceVault."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(test_client: TestClient) -> None:
    resp = test_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["product"] == "VoiceVault"


def test_upload_detail_stream_export_rag_and_delete(test_client: TestClient) -> None:
    upload = test_client.post(
        "/api/recordings",
        data={"title": "CS101 Backprop", "mode": "lecture"},
        files={"file": ("lecture.wav", b"RIFF0000WAVEfmt fakeaudio", "audio/wav")},
    )
    assert upload.status_code == 201
    rec = upload.json()["recording"]
    rec_id = rec["id"]
    assert rec["title"] == "CS101 Backprop"
    assert rec["embedded_segments"] == 3
    assert len(rec["segments"]) == 3
    assert len(rec["action_items"]) == 1

    # List recordings
    listing = test_client.get("/api/recordings")
    assert listing.status_code == 200
    assert len(listing.json()["recordings"]) == 1

    # Stream audio
    audio = test_client.get(f"/api/recordings/{rec_id}/audio")
    assert audio.status_code == 200
    assert audio.content.startswith(b"RIFF")

    # Export Markdown
    md = test_client.get(f"/api/recordings/{rec_id}/export.md")
    assert md.status_code == 200
    assert "# CS101 Backprop" in md.text
    assert "## Full Transcript" in md.text

    # Hybrid RAG Search & Q&A
    search = test_client.get("/api/rag/search", params={"q": "deadline"})
    assert search.status_code == 200
    assert search.json()["retrieval_mode"] == "hybrid_rrf"
    assert len(search.json()["results"]) >= 1

    ask = test_client.post("/api/rag/ask", json={"question": "When is assignment three due?"})
    assert ask.status_code == 200
    assert len(ask.json()["citations"]) >= 1

    # Rename & re-analyze
    renamed = test_client.patch(
        f"/api/recordings/{rec_id}",
        json={"title": "CS101 Backprop (Updated)", "mode": "meeting"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["recording"]["title"] == "CS101 Backprop (Updated)"
    assert renamed.json()["recording"]["mode"] == "meeting"

    reanalyzed = test_client.post(f"/api/recordings/{rec_id}/reanalyze")
    assert reanalyzed.status_code == 200
    assert reanalyzed.json()["recording"]["status"] == "ready"

    # Delete
    deleted = test_client.delete(f"/api/recordings/{rec_id}")
    assert deleted.status_code == 200
    assert test_client.get(f"/api/recordings/{rec_id}").status_code == 404


def test_background_upload_completes(test_client: TestClient) -> None:
    upload = test_client.post(
        "/api/recordings?background=true",
        data={"title": "Async Meet Class", "mode": "lecture"},
        files={"file": ("meet.webm", b"RIFF0000WAVEfmt asyncaudio", "audio/webm")},
    )
    assert upload.status_code == 201
    rec_id = upload.json()["recording"]["id"]
    detail = test_client.get(f"/api/recordings/{rec_id}")
    assert detail.status_code == 200
    assert detail.json()["recording"]["status"] in {"transcribing", "analyzing", "indexing", "ready"}


def test_empty_upload_rejected(test_client: TestClient) -> None:
    resp = test_client.post(
        "/api/recordings",
        data={"title": "Empty", "mode": "meeting"},
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400
