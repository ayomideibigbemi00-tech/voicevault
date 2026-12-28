"""Tests for analyzer JSON parsing and deterministic offline fallback."""

from __future__ import annotations

from voicevault.analyzer import _extract_json_object, extractive_fallback_analyze, format_timestamp
from voicevault.transcriber import TranscriptSegment, assign_turn_speakers


def test_format_timestamp() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(75.4) == "01:15"
    assert format_timestamp(3661) == "01:01:01"


def test_extract_json_object_handles_fenced_blocks() -> None:
    raw = '```json\n{"summary": "Short recap", "key_points": []}\n```'
    parsed = _extract_json_object(raw)
    assert parsed is not None
    assert parsed["summary"] == "Short recap"


def test_assign_turn_speakers_splits_on_pause() -> None:
    segs = assign_turn_speakers(
        [
            (0.0, 2.0, "Hello class."),
            (2.5, 4.0, "Let us begin."),
            (7.5, 9.0, "I have a question."),
        ],
        pause_threshold_sec=2.4,
    )
    assert [s.speaker for s in segs] == ["Speaker 1", "Speaker 1", "Speaker 2"]


def test_extractive_fallback_produces_summary_actions_and_flashcards() -> None:
    segs = [
        TranscriptSegment(
            0.0, 5.0, "Neural networks learn weights via gradient descent.", "Speaker 1"
        ),
        TranscriptSegment(6.0, 12.0, "Remember to submit your lab report on Friday.", "Speaker 2"),
    ]
    res = extractive_fallback_analyze("Deep Learning 101", "lecture", segs)
    assert res.provider == "extractive_fallback"
    assert "gradient descent" in res.summary
    assert len(res.action_items) == 1
    assert "submit" in res.action_items[0]["task"].lower()
    assert len(res.flashcards) >= 1
