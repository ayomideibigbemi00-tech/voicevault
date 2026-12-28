"""Offline (faster-whisper) and optional Cloud (Groq Whisper) transcription."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from .config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptSegment:
    start_sec: float
    end_sec: float
    text: str
    speaker: str = "Speaker 1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "speaker": self.speaker,
            "text": self.text,
        }


@dataclass(frozen=True)
class TranscriptResult:
    language: str
    duration_sec: float
    segments: list[TranscriptSegment]


class Transcriber(Protocol):
    def transcribe(self, audio_path: Path) -> TranscriptResult: ...
    def is_available(self) -> bool: ...
    def backend_name(self) -> str: ...


def assign_turn_speakers(
    raw_segments: list[tuple[float, float, str]],
    *,
    pause_threshold_sec: float = 2.4,
    max_speakers: int = 2,
) -> list[TranscriptSegment]:
    """Lightweight pause-based turn segmentation for single-mic recordings."""
    out: list[TranscriptSegment] = []
    current_speaker = 1
    prev_end: float | None = None

    for start, end, text in raw_segments:
        cleaned = " ".join(text.split())
        if not cleaned:
            continue
        if prev_end is not None and (start - prev_end) >= pause_threshold_sec:
            current_speaker = (current_speaker % max_speakers) + 1
        out.append(
            TranscriptSegment(
                start_sec=max(0.0, float(start)),
                end_sec=max(float(start), float(end)),
                text=cleaned,
                speaker=f"Speaker {current_speaker}",
            )
        )
        prev_end = float(end)
    return out


class WhisperTranscriber:
    """Dual transcriber: Groq Whisper API when GROQ_API_KEY is set, else local faster-whisper."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self._lock = threading.Lock()

    def _local_whisper_installed(self) -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        return bool(self.settings.groq_api_key) or self._local_whisper_installed()

    def backend_name(self) -> str:
        if self.settings.groq_api_key:
            return f"Groq ({self.settings.groq_whisper_model})"
        if self._local_whisper_installed():
            return f"Local Whisper ({self.settings.whisper_model})"
        return "unavailable"

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "No transcription backend available. Install faster-whisper locally "
                    "or set GROQ_API_KEY for hosted mode."
                ) from exc

            device = self.settings.whisper_device
            compute_type = self.settings.whisper_compute_type
            try:
                self._model = WhisperModel(
                    self.settings.whisper_model,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self.settings.whisper_cpu_threads,
                )
            except Exception as exc:
                if device != "cpu":
                    log.warning("Whisper %s init failed (%s); falling back to CPU int8", device, exc)
                    self._model = WhisperModel(
                        self.settings.whisper_model,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=self.settings.whisper_cpu_threads,
                    )
                else:
                    raise
            return self._model

    def _transcribe_groq(self, audio_path: Path) -> TranscriptResult:
        audio_bytes = audio_path.read_bytes()
        if len(audio_bytes) > 25 * 1024 * 1024:
            raise RuntimeError(
                "Audio exceeds Groq's 25 MB single-request limit. "
                "Upload a smaller audio clip (Opus/MP3) or run locally with faster-whisper."
            )
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                data={
                    "model": self.settings.groq_whisper_model,
                    "response_format": "verbose_json",
                },
                files={"file": (audio_path.name, audio_bytes, "application/octet-stream")},
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Groq Whisper error ({resp.status_code}): {resp.text[:240]}")

        payload = resp.json()
        raw: list[tuple[float, float, str]] = []
        max_end = 0.0
        for seg in payload.get("segments") or []:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", start))
            text = str(seg.get("text") or "")
            raw.append((start, end, text))
            if end > max_end:
                max_end = end
        if not raw and str(payload.get("text") or "").strip():
            dur = float(payload.get("duration") or 0.0)
            raw.append((0.0, dur, str(payload["text"]).strip()))
            max_end = dur

        duration = float(payload.get("duration") or max_end)
        language = str(payload.get("language") or "en")
        return TranscriptResult(
            language=language,
            duration_sec=round(duration, 2),
            segments=assign_turn_speakers(raw),
        )

    def transcribe(self, audio_path: Path) -> TranscriptResult:
        if self.settings.groq_api_key:
            return self._transcribe_groq(audio_path)

        model = self._get_model()
        segments_iter, info = model.transcribe(
            str(audio_path),
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 600},
            condition_on_previous_text=False,
            beam_size=5,
        )
        raw: list[tuple[float, float, str]] = []
        max_end = 0.0
        for seg in segments_iter:
            raw.append((float(seg.start), float(seg.end), str(seg.text)))
            if float(seg.end) > max_end:
                max_end = float(seg.end)

        duration = float(getattr(info, "duration", 0.0) or max_end)
        language = str(getattr(info, "language", "en") or "en")
        return TranscriptResult(
            language=language,
            duration_sec=round(duration, 2),
            segments=assign_turn_speakers(raw),
        )
