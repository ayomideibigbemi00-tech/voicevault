"""FastAPI HTTP API for VoiceVault (Local Edge AI & Hosted Multi-User modes)."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .auth import (
    hash_password,
    new_session_token,
    session_expiry_iso,
    validate_email,
    verify_password,
)
from .config import Settings
from .db import LOCAL_USER_ID
from .service import VoiceVaultService


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=1, max_length=128)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    recording_id: str | None = None
    limit: int = Field(default=6, ge=1, le=20)


class UpdateRecordingRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    mode: str | None = Field(default=None, pattern="^(lecture|meeting)$")


def create_app(
    settings: Settings | None = None,
    service: VoiceVaultService | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    svc = service or VoiceVaultService(cfg)

    app = FastAPI(title="VoiceVault", version=__version__)
    app.state.settings = cfg
    app.state.service = svc

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_current_user(
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        if not cfg.auth_required:
            return {"id": LOCAL_USER_ID, "name": "Local User", "email": "", "token": None}

        bearer: str | None = None
        if authorization and authorization.startswith("Bearer "):
            bearer = authorization.split(" ", 1)[1].strip()
        elif token:
            bearer = token.strip()

        if not bearer:
            raise HTTPException(status_code=401, detail="Sign in required.")
        user = svc.db.get_user_by_token(bearer)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session.")
        user["token"] = bearer
        return user

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        ollama_ok = False
        if not cfg.groq_api_key:
            try:
                async with httpx.AsyncClient(timeout=1.5) as client:
                    resp = await client.get(f"{cfg.ollama_url}/api/tags")
                    ollama_ok = resp.status_code == 200
            except Exception:
                ollama_ok = False
        llm_backend = (
            f"Groq ({cfg.groq_model})"
            if cfg.groq_api_key
            else (
                f"Gemini ({cfg.gemini_model})"
                if cfg.gemini_api_key
                else (f"Ollama ({cfg.ollama_model})" if ollama_ok else "Offline fallback")
            )
        )
        return {
            "ok": True,
            "product": "VoiceVault",
            "version": __version__,
            "auth_required": cfg.auth_required,
            "whisper_installed": svc.transcriber.is_available(),
            "whisper_backend": svc.transcriber.backend_name(),
            "whisper_model": cfg.whisper_model,
            "ollama_reachable": ollama_ok,
            "llm_backend": llm_backend,
            "ollama_model": cfg.ollama_model,
            "embed_model": cfg.embed_model,
        }

    # ---- Auth routes (used when VOICEVAULT_AUTH_REQUIRED=true) --------------

    @app.post("/api/auth/signup", status_code=201)
    def signup(req: SignupRequest) -> dict[str, Any]:
        name = req.name.strip()
        try:
            email = validate_email(req.email)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if svc.db.get_user_by_email(email) is not None:
            raise HTTPException(status_code=409, detail="An account with this email already exists.")

        user_id = f"u_{secrets.token_hex(8)}"
        user = svc.db.create_user(
            user_id=user_id,
            name=name,
            email=email,
            password_hash=hash_password(req.password),
        )
        token = new_session_token()
        svc.db.create_session(
            token=token,
            user_id=user_id,
            expires_at=session_expiry_iso(cfg.session_ttl_days),
        )
        return {"token": token, "user": user}

    @app.post("/api/auth/login")
    def login(req: LoginRequest) -> dict[str, Any]:
        email = req.email.strip().lower()
        row = svc.db.get_user_by_email(email)
        if row is None or not verify_password(req.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        token = new_session_token()
        svc.db.create_session(
            token=token,
            user_id=row["id"],
            expires_at=session_expiry_iso(cfg.session_ttl_days),
        )
        return {
            "token": token,
            "user": {"id": row["id"], "name": row["name"], "email": row["email"]},
        }

    @app.get("/api/auth/me")
    def get_me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return {
            "auth_required": cfg.auth_required,
            "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
        }

    @app.post("/api/auth/logout")
    def logout(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user.get("token"):
            svc.db.delete_session(user["token"])
        return {"ok": True}

    # ---- Recordings & RAG routes (strictly scoped to user["id"]) ------------

    @app.get("/api/recordings")
    def list_recordings(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        return {"recordings": svc.db.list_recordings(user_id=user["id"])}

    @app.post("/api/recordings", status_code=201)
    async def upload_recording(
        file: UploadFile = File(...),
        title: str = Form(default=""),
        mode: str = Form(default="lecture"),
        background: bool = Query(default=False),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        audio_bytes = await file.read()
        try:
            record = await svc.ingest_audio(
                user_id=user["id"],
                audio_bytes=audio_bytes,
                filename=file.filename or "recording.webm",
                mime_type=file.content_type or "audio/webm",
                title=title,
                mode=mode,
                background=background,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"recording": record}

    @app.get("/api/recordings/{recording_id}")
    def get_recording(
        recording_id: str, user: dict[str, Any] = Depends(get_current_user)
    ) -> dict[str, Any]:
        rec = svc.db.get_recording(recording_id, user_id=user["id"])
        if rec is None:
            raise HTTPException(status_code=404, detail="Recording not found.")
        return {"recording": rec}

    @app.patch("/api/recordings/{recording_id}")
    def update_recording(
        recording_id: str,
        req: UpdateRecordingRequest,
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        ok = svc.db.update_metadata(
            recording_id, user_id=user["id"], title=req.title, mode=req.mode
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Recording not found or no changes.")
        rec = svc.db.get_recording(recording_id, user_id=user["id"])
        return {"recording": rec}

    @app.post("/api/recordings/{recording_id}/reanalyze")
    async def reanalyze_recording(
        recording_id: str, user: dict[str, Any] = Depends(get_current_user)
    ) -> dict[str, Any]:
        rec = await svc.reanalyze_recording(recording_id, user_id=user["id"])
        if rec is None:
            raise HTTPException(status_code=404, detail="Recording not found.")
        return {"recording": rec}

    @app.get("/api/recordings/{recording_id}/audio")
    def stream_audio(
        recording_id: str, user: dict[str, Any] = Depends(get_current_user)
    ) -> FileResponse:
        rec = svc.db.get_recording(recording_id, user_id=user["id"])
        if rec is None:
            raise HTTPException(status_code=404, detail="Recording not found.")
        path = Path(rec["audio_path"])
        if not path.exists():
            raise HTTPException(status_code=404, detail="Audio file missing on disk.")
        return FileResponse(path, media_type=rec["mime_type"], filename=rec["filename"])

    @app.get("/api/recordings/{recording_id}/export.md")
    def export_markdown(
        recording_id: str, user: dict[str, Any] = Depends(get_current_user)
    ) -> PlainTextResponse:
        md = svc.export_markdown(recording_id, user_id=user["id"])
        if md is None:
            raise HTTPException(status_code=404, detail="Recording not found.")
        return PlainTextResponse(
            md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{recording_id}.md"'},
        )

    @app.delete("/api/recordings/{recording_id}")
    def delete_recording(
        recording_id: str, user: dict[str, Any] = Depends(get_current_user)
    ) -> dict[str, Any]:
        if not svc.delete_recording(recording_id, user_id=user["id"]):
            raise HTTPException(status_code=404, detail="Recording not found.")
        return {"deleted": True, "id": recording_id}

    @app.get("/api/rag/search")
    async def rag_search(
        q: str = Query(..., min_length=1, max_length=500),
        recording_id: str | None = None,
        limit: int = Query(default=6, ge=1, le=20),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        hits, mode = await svc.rag.retrieve(
            q, user_id=user["id"], recording_id=recording_id, limit=limit
        )
        return {"query": q, "retrieval_mode": mode, "results": hits}

    @app.post("/api/rag/ask")
    async def rag_ask(
        req: AskRequest, user: dict[str, Any] = Depends(get_current_user)
    ) -> dict[str, Any]:
        return await svc.rag.ask(
            req.question,
            user_id=user["id"],
            recording_id=req.recording_id,
            limit=req.limit,
        )

    # Serve built React frontend in production if present
    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            candidate = frontend_dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(frontend_dist / "index.html")

    return app


app = create_app()
