"""Core VoiceVault orchestration service with per-user isolation and background jobs."""

from __future__ import annotations

import asyncio
import logging
import secrets
from pathlib import Path
from typing import Any

from .analyzer import LocalAnalyzer, format_timestamp
from .config import Settings
from .db import LOCAL_USER_ID, Database
from .rag import VaultRAG
from .transcriber import Transcriber, TranscriptSegment, WhisperTranscriber

log = logging.getLogger(__name__)
ALLOWED_MODES = {"lecture", "meeting"}


def _safe_suffix(filename: str) -> str:
    ext = Path(filename or "recording.webm").suffix.lower()
    if ext in {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4"}:
        return ext
    return ".webm"


class VoiceVaultService:
    def __init__(
        self,
        settings: Settings,
        db: Database | None = None,
        transcriber: Transcriber | None = None,
        analyzer: LocalAnalyzer | None = None,
        rag: VaultRAG | None = None,
    ) -> None:
        self.settings = settings
        self.settings.audio_dir.mkdir(parents=True, exist_ok=True)
        self.db = db or Database(settings.db_path)
        self.transcriber = transcriber or WhisperTranscriber(settings)
        self.analyzer = analyzer or LocalAnalyzer(settings)
        self.rag = rag or VaultRAG(settings, self.db)
        self._tasks: set[asyncio.Task[Any]] = set()

    def _validate_and_save_audio(
        self,
        *,
        user_id: str,
        audio_bytes: bytes,
        filename: str,
        mime_type: str,
        title: str | None,
        mode: str,
    ) -> tuple[str, str, str, Path]:
        if not audio_bytes:
            raise ValueError("Audio file is empty.")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(audio_bytes) > max_bytes:
            raise ValueError(f"Audio file exceeds {self.settings.max_upload_mb} MB limit.")

        clean_mode = mode.strip().lower()
        if clean_mode not in ALLOWED_MODES:
            clean_mode = "lecture"

        rec_id = secrets.token_hex(8)
        suffix = _safe_suffix(filename)
        stored_path = self.settings.audio_dir / f"{rec_id}{suffix}"
        stored_path.write_bytes(audio_bytes)

        clean_title = (title or "").strip() or Path(filename or "Recording").stem.replace("_", " ")
        self.db.create_pending_recording(
            recording_id=rec_id,
            user_id=user_id,
            title=clean_title,
            mode=clean_mode,
            filename=filename or f"recording{suffix}",
            mime_type=mime_type or "audio/webm",
            audio_path=str(stored_path),
        )
        return rec_id, clean_title, clean_mode, stored_path

    async def process_recording(
        self,
        rec_id: str,
        user_id: str,
        title: str,
        mode: str,
        stored_path: Path,
    ) -> dict[str, Any]:
        try:
            self.db.update_status(
                rec_id,
                status="transcribing",
                progress_message=f"Transcribing speech ({self.transcriber.backend_name()})…",
            )
            transcript = await asyncio.to_thread(self.transcriber.transcribe, stored_path)

            self.db.update_status(
                rec_id,
                status="analyzing",
                progress_message="Generating summary, takeaways, actions & flashcards…",
            )
            analysis = await self.analyzer.analyze(
                title=title,
                mode=mode,
                segments=transcript.segments,
            )

            self.db.update_status(
                rec_id,
                status="indexing",
                progress_message="Indexing transcript for Hybrid RAG search…",
            )
            seg_dicts = [s.to_dict() for s in transcript.segments]
            seg_ids = self.db.complete_recording(
                recording_id=rec_id,
                duration_sec=transcript.duration_sec,
                language=transcript.language,
                summary=analysis.summary,
                key_points=analysis.key_points,
                action_items=analysis.action_items,
                flashcards=analysis.flashcards,
                analysis_provider=analysis.provider,
                segments=seg_dicts,
            )
            embedded_count = await self.rag.index_segments(
                rec_id,
                seg_ids,
                [s.text for s in transcript.segments],
            )
            rec = self.db.get_recording(rec_id, user_id=user_id)
            assert rec is not None
            rec["embedded_segments"] = embedded_count
            return rec
        except Exception as exc:
            log.exception("Processing failed for recording %s", rec_id)
            self.db.update_status(
                rec_id,
                status="error",
                progress_message="",
                error_message=str(exc),
            )
            raise

    async def ingest_audio(
        self,
        *,
        user_id: str = LOCAL_USER_ID,
        audio_bytes: bytes,
        filename: str,
        mime_type: str,
        title: str | None = None,
        mode: str = "lecture",
        background: bool = False,
    ) -> dict[str, Any]:
        rec_id, clean_title, clean_mode, stored_path = self._validate_and_save_audio(
            user_id=user_id,
            audio_bytes=audio_bytes,
            filename=filename,
            mime_type=mime_type,
            title=title,
            mode=mode,
        )
        if background:
            task = asyncio.create_task(
                self._run_background(rec_id, user_id, clean_title, clean_mode, stored_path)
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            rec = self.db.get_recording(rec_id, user_id=user_id)
            assert rec is not None
            return rec

        try:
            return await self.process_recording(rec_id, user_id, clean_title, clean_mode, stored_path)
        except Exception:
            self.delete_recording(rec_id, user_id=user_id)
            raise

    async def _run_background(
        self,
        rec_id: str,
        user_id: str,
        title: str,
        mode: str,
        stored_path: Path,
    ) -> None:
        try:
            await self.process_recording(rec_id, user_id, title, mode, stored_path)
        except Exception:
            pass

    async def reanalyze_recording(
        self, recording_id: str, *, user_id: str = LOCAL_USER_ID
    ) -> dict[str, Any] | None:
        rec = self.db.get_recording(recording_id, user_id=user_id)
        if rec is None:
            return None
        segments = [
            TranscriptSegment(
                start_sec=float(s["start_sec"]),
                end_sec=float(s["end_sec"]),
                text=str(s["text"]),
                speaker=str(s["speaker"]),
            )
            for s in rec["segments"]
        ]
        analysis = await self.analyzer.analyze(
            title=rec["title"],
            mode=rec["mode"],
            segments=segments,
        )
        self.db.update_analysis(
            recording_id,
            summary=analysis.summary,
            key_points=analysis.key_points,
            action_items=analysis.action_items,
            flashcards=analysis.flashcards,
            analysis_provider=analysis.provider,
        )
        return self.db.get_recording(recording_id, user_id=user_id)

    def delete_recording(self, recording_id: str, *, user_id: str = LOCAL_USER_ID) -> bool:
        deleted = self.db.delete_recording(recording_id, user_id=user_id)
        if deleted is None:
            return False
        audio_path = Path(deleted["audio_path"])
        audio_path.unlink(missing_ok=True)
        return True

    def export_markdown(self, recording_id: str, *, user_id: str = LOCAL_USER_ID) -> str | None:
        rec = self.db.get_recording(recording_id, user_id=user_id)
        if rec is None:
            return None

        lines = [
            f"# {rec['title']}",
            "",
            f"- **Mode:** {rec['mode'].title()}",
            f"- **Duration:** {format_timestamp(rec['duration_sec'])}",
            f"- **Language:** {rec['language']}",
            "",
            "## Summary",
            rec["summary"] or "_No summary available._",
            "",
        ]
        if rec["key_points"]:
            lines.append("## Key Points")
            for kp in rec["key_points"]:
                lines.append(f"- **[{format_timestamp(kp['start_sec'])}]** {kp['text']}")
            lines.append("")
        if rec["action_items"]:
            lines.append("## Action Items")
            for item in rec["action_items"]:
                lines.append(
                    f"- [ ] **[{format_timestamp(item['start_sec'])}]** "
                    f"({item['owner']}) {item['task']}"
                )
            lines.append("")
        if rec["flashcards"]:
            lines.append("## Study Flashcards")
            for idx, card in enumerate(rec["flashcards"], start=1):
                lines.append(
                    f"**Q{idx} ({format_timestamp(card['start_sec'])}):** {card['question']}"
                )
                lines.append(f"**A{idx}:** {card['answer']}")
                lines.append("")
        lines.append("## Full Transcript")
        for seg in rec["segments"]:
            lines.append(
                f"- **[{format_timestamp(seg['start_sec'])} · {seg['speaker']}]** {seg['text']}"
            )
        return "\n".join(lines).strip() + "\n"
