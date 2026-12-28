"""SQLite WAL + FTS5 persistence layer for VoiceVault (with per-user isolation)."""

from __future__ import annotations

import json
import sqlite3
from array import array
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .auth import hash_session_token, is_expired

LOCAL_USER_ID = "local"


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def pack_vector(values: list[float]) -> bytes:
    arr = array("f", (float(v) for v in values))
    return arr.tobytes()


def unpack_vector(blob: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


class Database:
    """Thread-safe per-call SQLite WAL wrapper with FTS5 transcript search and user isolation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS recordings (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'local',
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'lecture',
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    language TEXT NOT NULL DEFAULT 'en',
                    status TEXT NOT NULL DEFAULT 'ready',
                    progress_message TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    analysis_provider TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    key_points_json TEXT NOT NULL DEFAULT '[]',
                    action_items_json TEXT NOT NULL DEFAULT '[]',
                    flashcards_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                    idx INTEGER NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    speaker TEXT NOT NULL DEFAULT 'Speaker 1',
                    text TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_segments_recording
                    ON segments(recording_id, idx);

                CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                    text,
                    recording_id UNINDEXED,
                    segment_id UNINDEXED,
                    tokenize = 'porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS segment_embeddings (
                    segment_id INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                    recording_id TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_embeddings_recording
                    ON segment_embeddings(recording_id);
                """
            )
            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(recordings)").fetchall()
            }
            for col_name, col_def in [
                ("user_id", "TEXT NOT NULL DEFAULT 'local'"),
                ("progress_message", "TEXT NOT NULL DEFAULT ''"),
                ("error_message", "TEXT NOT NULL DEFAULT ''"),
                ("analysis_provider", "TEXT NOT NULL DEFAULT ''"),
            ]:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE recordings ADD COLUMN {col_name} {col_def}")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_recordings_user ON recordings(user_id, created_at DESC)"
            )

    # ---- Users & Sessions ---------------------------------------------------

    def create_user(
        self, *, user_id: str, name: str, email: str, password_hash: str
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, name, email, password_hash, now),
            )
        return {"id": user_id, "name": name, "email": email}

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, name, email, password_hash FROM users WHERE email = ?", (email,)
            ).fetchone()
        return dict(row) if row else None

    def create_session(self, *, token: str, user_id: str, expires_at: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (hash_session_token(token), user_id, expires_at, utc_now_iso()),
            )

    def get_user_by_token(self, token: str) -> dict[str, Any] | None:
        th = hash_session_token(token)
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.name, u.email, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (th,),
            ).fetchone()
            if row is None:
                return None
            if is_expired(row["expires_at"]):
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (th,))
                return None
            return {"id": row["id"], "name": row["name"], "email": row["email"]}

    def delete_session(self, token: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (hash_session_token(token),))

    # ---- Recordings ---------------------------------------------------------

    def create_pending_recording(
        self,
        *,
        recording_id: str,
        user_id: str = LOCAL_USER_ID,
        title: str,
        mode: str,
        filename: str,
        mime_type: str,
        audio_path: str,
    ) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO recordings (
                    id, user_id, title, mode, filename, mime_type, audio_path,
                    status, progress_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'transcribing', 'Transcribing audio…', ?, ?)
                """,
                (recording_id, user_id, title, mode, filename, mime_type, audio_path, now, now),
            )

    def update_status(
        self,
        recording_id: str,
        *,
        status: str,
        progress_message: str = "",
        error_message: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE recordings
                SET status = ?, progress_message = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, progress_message, error_message, utc_now_iso(), recording_id),
            )

    def complete_recording(
        self,
        *,
        recording_id: str,
        duration_sec: float,
        language: str,
        summary: str,
        key_points: list[dict[str, Any]],
        action_items: list[dict[str, Any]],
        flashcards: list[dict[str, Any]],
        analysis_provider: str,
        segments: list[dict[str, Any]],
    ) -> list[int]:
        now = utc_now_iso()
        segment_ids: list[int] = []
        with self.connect() as conn:
            conn.execute("DELETE FROM segments_fts WHERE recording_id = ?", (recording_id,))
            conn.execute("DELETE FROM segments WHERE recording_id = ?", (recording_id,))
            conn.execute(
                """
                UPDATE recordings
                SET duration_sec = ?, language = ?, status = 'ready',
                    progress_message = '', error_message = '',
                    analysis_provider = ?, summary = ?,
                    key_points_json = ?, action_items_json = ?, flashcards_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    float(duration_sec),
                    language,
                    analysis_provider,
                    summary,
                    json.dumps(key_points),
                    json.dumps(action_items),
                    json.dumps(flashcards),
                    now,
                    recording_id,
                ),
            )
            for idx, seg in enumerate(segments):
                cur = conn.execute(
                    """
                    INSERT INTO segments (recording_id, idx, start_sec, end_sec, speaker, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        recording_id,
                        idx,
                        float(seg["start_sec"]),
                        float(seg["end_sec"]),
                        str(seg.get("speaker") or "Speaker 1"),
                        str(seg["text"]).strip(),
                    ),
                )
                seg_id = int(cur.lastrowid)
                segment_ids.append(seg_id)
                conn.execute(
                    "INSERT INTO segments_fts (text, recording_id, segment_id) VALUES (?, ?, ?)",
                    (str(seg["text"]).strip(), recording_id, seg_id),
                )
        return segment_ids

    def create_recording(
        self,
        *,
        recording_id: str,
        user_id: str = LOCAL_USER_ID,
        title: str,
        mode: str,
        filename: str,
        mime_type: str,
        audio_path: str,
        duration_sec: float,
        language: str,
        summary: str,
        key_points: list[dict[str, Any]],
        action_items: list[dict[str, Any]],
        flashcards: list[dict[str, Any]],
        segments: list[dict[str, Any]],
        analysis_provider: str = "",
    ) -> list[int]:
        self.create_pending_recording(
            recording_id=recording_id,
            user_id=user_id,
            title=title,
            mode=mode,
            filename=filename,
            mime_type=mime_type,
            audio_path=audio_path,
        )
        return self.complete_recording(
            recording_id=recording_id,
            duration_sec=duration_sec,
            language=language,
            summary=summary,
            key_points=key_points,
            action_items=action_items,
            flashcards=flashcards,
            analysis_provider=analysis_provider,
            segments=segments,
        )

    def update_metadata(
        self,
        recording_id: str,
        *,
        user_id: str = LOCAL_USER_ID,
        title: str | None = None,
        mode: str | None = None,
    ) -> bool:
        updates: list[str] = []
        params: list[Any] = []
        if title is not None and title.strip():
            updates.append("title = ?")
            params.append(title.strip())
        if mode is not None and mode in {"lecture", "meeting"}:
            updates.append("mode = ?")
            params.append(mode)
        if not updates:
            return False
        updates.append("updated_at = ?")
        params.append(utc_now_iso())
        params.extend([recording_id, user_id])
        with self.connect() as conn:
            cur = conn.execute(
                f"UPDATE recordings SET {', '.join(updates)} WHERE id = ? AND user_id = ?",
                params,
            )
        return cur.rowcount > 0

    def update_analysis(
        self,
        recording_id: str,
        *,
        summary: str,
        key_points: list[dict[str, Any]],
        action_items: list[dict[str, Any]],
        flashcards: list[dict[str, Any]],
        analysis_provider: str,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE recordings
                SET status = 'ready', progress_message = '', error_message = '',
                    analysis_provider = ?, summary = ?,
                    key_points_json = ?, action_items_json = ?, flashcards_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    analysis_provider,
                    summary,
                    json.dumps(key_points),
                    json.dumps(action_items),
                    json.dumps(flashcards),
                    utc_now_iso(),
                    recording_id,
                ),
            )

    def save_embeddings(
        self,
        *,
        recording_id: str,
        model: str,
        items: list[tuple[int, list[float]]],
    ) -> None:
        if not items:
            return
        with self.connect() as conn:
            for seg_id, vec in items:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO segment_embeddings
                        (segment_id, recording_id, model, dim, vector_blob)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (seg_id, recording_id, model, len(vec), pack_vector(vec)),
                )

    def list_recordings(self, *, user_id: str = LOCAL_USER_ID) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.title, r.mode, r.filename, r.duration_sec, r.language,
                       r.status, r.progress_message, r.error_message, r.analysis_provider,
                       r.summary, r.created_at,
                       (SELECT COUNT(*) FROM segments s WHERE s.recording_id = r.id) AS segment_count
                FROM recordings r
                WHERE r.user_id = ?
                ORDER BY r.created_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recording(
        self, recording_id: str, *, user_id: str = LOCAL_USER_ID
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM recordings WHERE id = ? AND user_id = ?",
                (recording_id, user_id),
            ).fetchone()
            if row is None:
                return None
            segs = conn.execute(
                """
                SELECT id, idx, start_sec, end_sec, speaker, text
                FROM segments
                WHERE recording_id = ?
                ORDER BY idx ASC
                """,
                (recording_id,),
            ).fetchall()

        data = dict(row)
        data["key_points"] = json.loads(data.pop("key_points_json") or "[]")
        data["action_items"] = json.loads(data.pop("action_items_json") or "[]")
        data["flashcards"] = json.loads(data.pop("flashcards_json") or "[]")
        data["segments"] = [dict(s) for s in segs]
        return data

    def delete_recording(
        self, recording_id: str, *, user_id: str = LOCAL_USER_ID
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, audio_path FROM recordings WHERE id = ? AND user_id = ?",
                (recording_id, user_id),
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM segments_fts WHERE recording_id = ?", (recording_id,))
            conn.execute(
                "DELETE FROM recordings WHERE id = ? AND user_id = ?",
                (recording_id, user_id),
            )
            return dict(row)

    def search_fts(
        self,
        query: str,
        *,
        user_id: str = LOCAL_USER_ID,
        recording_id: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        tokens = [t for t in "".join(ch if ch.isalnum() else " " for ch in query).split() if t]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:12])
        sql = """
            SELECT s.id AS segment_id, s.recording_id, r.title AS recording_title,
                   s.start_sec, s.end_sec, s.speaker, s.text,
                   bm25(segments_fts) AS rank
            FROM segments_fts
            JOIN segments s ON s.id = segments_fts.segment_id
            JOIN recordings r ON r.id = s.recording_id
            WHERE segments_fts MATCH ? AND r.user_id = ?
        """
        params: list[Any] = [fts_query, user_id]
        if recording_id:
            sql += " AND s.recording_id = ?"
            params.append(recording_id)
        sql += " ORDER BY rank ASC LIMIT ?"
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def load_embeddings(
        self,
        *,
        user_id: str = LOCAL_USER_ID,
        recording_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT e.segment_id, e.recording_id, r.title AS recording_title,
                   s.start_sec, s.end_sec, s.speaker, s.text, e.vector_blob
            FROM segment_embeddings e
            JOIN segments s ON s.id = e.segment_id
            JOIN recordings r ON r.id = s.recording_id
            WHERE r.user_id = ?
        """
        params: list[Any] = [user_id]
        if recording_id:
            sql += " AND e.recording_id = ?"
            params.append(recording_id)
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["vector"] = unpack_vector(item.pop("vector_blob"))
            out.append(item)
        return out
