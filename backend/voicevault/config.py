"""Configuration for VoiceVault (supports Local Edge AI and Hosted Cloud modes)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    audio_dir: Path
    db_path: Path
    auth_required: bool
    session_ttl_days: int
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_cpu_threads: int
    ollama_url: str
    ollama_model: str
    embed_model: str
    groq_api_key: str
    groq_model: str
    groq_whisper_model: str
    gemini_api_key: str
    gemini_model: str
    max_upload_mb: int
    cors_origins: tuple[str, ...]

    @classmethod
    def from_env(cls, data_dir: Path | None = None) -> Settings:
        root = data_dir or Path(os.getenv("VOICEVAULT_DATA_DIR", "data")).resolve()
        audio_dir = root / "audio"
        db_path = Path(os.getenv("VOICEVAULT_DB_PATH", str(root / "voicevault.db"))).resolve()
        raw_origins = os.getenv(
            "VOICEVAULT_CORS_ORIGINS",
            "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:8770,http://localhost:8770",
        )
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        return cls(
            data_dir=root,
            audio_dir=audio_dir,
            db_path=db_path,
            auth_required=_env_bool("VOICEVAULT_AUTH_REQUIRED", False),
            session_ttl_days=int(os.getenv("VOICEVAULT_SESSION_TTL_DAYS", "30")),
            whisper_model=os.getenv("VOICEVAULT_WHISPER_MODEL", "base"),
            whisper_device=os.getenv("VOICEVAULT_WHISPER_DEVICE", "cpu"),
            whisper_compute_type=os.getenv("VOICEVAULT_WHISPER_COMPUTE", "int8"),
            whisper_cpu_threads=int(os.getenv("VOICEVAULT_WHISPER_THREADS", "4")),
            ollama_url=os.getenv("VOICEVAULT_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
            ollama_model=os.getenv("VOICEVAULT_OLLAMA_MODEL", "gemma4:e4b"),
            embed_model=os.getenv("VOICEVAULT_EMBED_MODEL", "nomic-embed-text"),
            groq_api_key=(
                os.getenv("VOICEVAULT_GROQ_API_KEY") or os.getenv("GROQ_API_KEY") or ""
            ).strip(),
            groq_model=os.getenv("VOICEVAULT_GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
            groq_whisper_model=os.getenv(
                "VOICEVAULT_GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"
            ).strip(),
            gemini_api_key=(
                os.getenv("VOICEVAULT_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
            ).strip(),
            gemini_model=os.getenv("VOICEVAULT_GEMINI_MODEL", "gemini-2.5-flash").strip(),
            max_upload_mb=int(os.getenv("VOICEVAULT_MAX_UPLOAD_MB", "300")),
            cors_origins=origins,
        )
