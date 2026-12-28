"""Structured note, action-item, and flashcard extraction (Ollama, Groq, Gemini, or offline fallback)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings
from .transcriber import TranscriptSegment

log = logging.getLogger(__name__)

_ACTION_PATTERNS = re.compile(
    r"\b(todo|to do|need to|should|must|will send|follow up|submit|review|prepare|deadline|schedule|remember to)\b",
    re.IGNORECASE,
)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


@dataclass(frozen=True)
class AnalysisResult:
    summary: str
    key_points: list[dict[str, Any]]
    action_items: list[dict[str, Any]]
    flashcards: list[dict[str, Any]]
    provider: str  # "ollama" | "groq" | "gemini" | "extractive_fallback"


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _sanitize_analysis(payload: dict[str, Any], max_sec: float, provider: str) -> AnalysisResult:
    summary = str(payload.get("summary") or "").strip()

    key_points: list[dict[str, Any]] = []
    for item in payload.get("key_points") or []:
        if isinstance(item, str) and item.strip():
            key_points.append({"text": item.strip(), "start_sec": 0.0})
        elif isinstance(item, dict) and str(item.get("text") or "").strip():
            sec = max(0.0, min(max_sec, float(item.get("start_sec") or 0.0)))
            key_points.append({"text": str(item["text"]).strip(), "start_sec": round(sec, 2)})

    action_items: list[dict[str, Any]] = []
    for item in payload.get("action_items") or []:
        if isinstance(item, str) and item.strip():
            action_items.append({"task": item.strip(), "owner": "Unassigned", "start_sec": 0.0})
        elif isinstance(item, dict) and str(item.get("task") or "").strip():
            sec = max(0.0, min(max_sec, float(item.get("start_sec") or 0.0)))
            action_items.append(
                {
                    "task": str(item["task"]).strip(),
                    "owner": str(item.get("owner") or "Unassigned").strip(),
                    "start_sec": round(sec, 2),
                }
            )

    flashcards: list[dict[str, Any]] = []
    for item in payload.get("flashcards") or []:
        if isinstance(item, dict):
            q = str(item.get("question") or "").strip()
            a = str(item.get("answer") or "").strip()
            if q and a:
                sec = max(0.0, min(max_sec, float(item.get("start_sec") or 0.0)))
                flashcards.append({"question": q, "answer": a, "start_sec": round(sec, 2)})

    return AnalysisResult(
        summary=summary,
        key_points=key_points[:10],
        action_items=action_items[:10],
        flashcards=flashcards[:10],
        provider=provider,
    )


def extractive_fallback_analyze(
    title: str,
    mode: str,
    segments: list[TranscriptSegment],
) -> AnalysisResult:
    """Deterministic zero-LLM fallback when no local or cloud LLM is reachable."""
    if not segments:
        return AnalysisResult(
            summary=f"No spoken content detected in '{title}'.",
            key_points=[],
            action_items=[],
            flashcards=[],
            provider="extractive_fallback",
        )

    lead_texts = [s.text for s in segments[:3]]
    summary = " ".join(lead_texts)
    if len(summary) > 360:
        summary = summary[:357].rsplit(" ", 1)[0] + "..."

    step = max(1, len(segments) // 5)
    key_points = [
        {"text": s.text, "start_sec": round(s.start_sec, 2)} for s in segments[::step][:6]
    ]

    action_items = [
        {"task": s.text, "owner": s.speaker, "start_sec": round(s.start_sec, 2)}
        for s in segments
        if _ACTION_PATTERNS.search(s.text)
    ][:6]

    flashcards: list[dict[str, Any]] = []
    if mode == "lecture":
        for idx, kp in enumerate(key_points[:4], start=1):
            flashcards.append(
                {
                    "question": f"What key concept was covered around {format_timestamp(kp['start_sec'])} in '{title}' (#{idx})?",
                    "answer": kp["text"],
                    "start_sec": kp["start_sec"],
                }
            )

    return AnalysisResult(
        summary=summary,
        key_points=key_points,
        action_items=action_items,
        flashcards=flashcards,
        provider="extractive_fallback",
    )


def _build_transcript_for_llm(segments: list[TranscriptSegment], max_chars: int = 16000) -> str:
    """Build a timestamped transcript covering the full recording even for 1-2 hour lectures."""
    lines = [f"[{s.start_sec:.1f}s | {s.speaker}] {s.text}" for s in segments]
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full

    avg_len = max(1, len(full) // len(lines))
    budget_lines = max(20, max_chars // avg_len)
    step = max(1, len(lines) / budget_lines)
    sampled = [lines[int(i * step)] for i in range(budget_lines) if int(i * step) < len(lines)]
    if sampled and sampled[-1] != lines[-1]:
        sampled.append(lines[-1])
    return "\n".join(sampled)[:max_chars]


async def call_llm_text(settings: Settings, prompt: str, *, json_mode: bool = False) -> tuple[str | None, str]:
    """Call configured LLM backend (Groq / Gemini in hosted mode, Ollama locally)."""
    # 1. Groq API (fast hosted free tier)
    if settings.groq_api_key:
        try:
            body: dict[str, Any] = {
                "model": settings.groq_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json=body,
                )
            if resp.status_code == 200:
                choices = resp.json().get("choices") or []
                content = (choices[0].get("message", {}).get("content") or "").strip() if choices else ""
                if content:
                    return content, "groq"
        except Exception as exc:
            log.info("Groq LLM unavailable (%s)", exc)

    # 2. Gemini API (backup cloud free tier)
    if settings.gemini_api_key:
        try:
            gen_cfg: dict[str, Any] = {"temperature": 0.2}
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent",
                    headers={"x-goog-api-key": settings.gemini_api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": gen_cfg,
                    },
                )
            if resp.status_code == 200:
                cands = resp.json().get("candidates") or []
                parts = cands[0].get("content", {}).get("parts", []) if cands else []
                content = "".join(p.get("text", "") for p in parts).strip()
                if content:
                    return content, "gemini"
        except Exception as exc:
            log.info("Gemini LLM unavailable (%s)", exc)

    # 3. Local Ollama (100% offline edge AI)
    try:
        ollama_body: dict[str, Any] = {
            "model": settings.ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if json_mode:
            ollama_body["format"] = "json"
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{settings.ollama_url}/api/chat", json=ollama_body)
        if resp.status_code == 200:
            content = (resp.json().get("message", {}).get("content") or "").strip()
            if content:
                return content, "ollama"
    except Exception as exc:
        log.info("Ollama unavailable (%s)", exc)

    return None, "none"


class LocalAnalyzer:
    """Extracts structured study/meeting intelligence using available local or cloud LLM."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def analyze(
        self,
        *,
        title: str,
        mode: str,
        segments: list[TranscriptSegment],
    ) -> AnalysisResult:
        if not segments:
            return extractive_fallback_analyze(title, mode, segments)

        max_sec = max((s.end_sec for s in segments), default=0.0)
        transcript_block = _build_transcript_for_llm(segments)

        prompt = (
            f"You are VoiceVault, a {mode} intelligence assistant.\n"
            f"Analyze this timestamped transcript titled '{title}' and return ONLY valid JSON "
            "with this exact schema:\n"
            "{\n"
            '  "summary": "2-4 sentence clear overview",\n'
            '  "key_points": [{"text": "concise takeaway", "start_sec": 12.5}],\n'
            '  "action_items": [{"task": "concrete next step", "owner": "Speaker 1 or name", "start_sec": 45.0}],\n'
            '  "flashcards": [{"question": "active-recall question", "answer": "clear concise answer", "start_sec": 20.0}]\n'
            "}\n"
            "Rules:\n"
            "- Ground every item strictly in the transcript; use real start_sec numbers from the brackets.\n"
            "- For lectures, generate 3-6 high-quality study flashcards.\n"
            "- For meetings, prioritize concrete action_items (flashcards may be empty if not relevant).\n"
            "- Output JSON only, no markdown commentary.\n\n"
            f"TRANSCRIPT:\n{transcript_block}"
        )

        raw_text, provider = await call_llm_text(self.settings, prompt, json_mode=True)
        if raw_text:
            parsed = _extract_json_object(raw_text)
            if parsed and parsed.get("summary"):
                return _sanitize_analysis(parsed, max_sec, provider)

        return extractive_fallback_analyze(title, mode, segments)
