"""
SQLite persistence for the multi-source design (docs/ARCHITECTURE.md). One
database per project (projects/<name>/analysis/project.db) - callers
always pass that project's db_path, never a shared global path.

Deliberately thin - plain SQL via stdlib sqlite3, no ORM.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

SYNC_STATUSES = ("pending", "matched", "partial", "low_confidence", "unmatched", "error")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open (and initialize if needed) the SQLite database at db_path.
    Use ':memory:' for an ephemeral in-process database (handy for tests)."""
    db_path = str(db_path)
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    conn.executescript(schema_sql)
    conn.commit()


@contextmanager
def open_db(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRecord:
    id: str
    name: str
    video_path: str
    subtitles_path: str
    subtitles_language: str
    transcript_path: Optional[str]
    transcript_language: Optional[str]
    duration: Optional[float]
    fps: Optional[float]
    width: Optional[int]
    height: Optional[int]
    subtitle_offset: float
    offset_confidence: Optional[float]


def upsert_source(
    conn: sqlite3.Connection,
    *,
    source_id: str,
    name: str,
    video_path: str,
    subtitles_path: str,
    subtitles_language: str = "en",
    transcript_path: str | None = None,
    transcript_language: str | None = None,
    duration: float | None = None,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
) -> None:
    """Insert or update a source row (keyed by source_id, matching its
    source.yaml). Does not touch subtitle_offset/offset_confidence on
    update - use set_subtitle_offset for that, explicitly."""
    conn.execute(
        """
        INSERT INTO sources
            (id, name, video_path, subtitles_path, subtitles_language,
             transcript_path, transcript_language, duration, fps, width, height)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name=excluded.name, video_path=excluded.video_path,
            subtitles_path=excluded.subtitles_path, subtitles_language=excluded.subtitles_language,
            transcript_path=excluded.transcript_path, transcript_language=excluded.transcript_language,
            duration=excluded.duration, fps=excluded.fps, width=excluded.width, height=excluded.height
        """,
        (source_id, name, video_path, subtitles_path, subtitles_language,
         transcript_path, transcript_language, duration, fps, width, height),
    )
    conn.commit()


def _source_from_row(r: sqlite3.Row) -> SourceRecord:
    return SourceRecord(
        id=r["id"], name=r["name"], video_path=r["video_path"], subtitles_path=r["subtitles_path"],
        subtitles_language=r["subtitles_language"], transcript_path=r["transcript_path"],
        transcript_language=r["transcript_language"], duration=r["duration"], fps=r["fps"],
        width=r["width"], height=r["height"], subtitle_offset=r["subtitle_offset"],
        offset_confidence=r["offset_confidence"],
    )


def get_source(conn: sqlite3.Connection, source_id: str) -> Optional[SourceRecord]:
    row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    return _source_from_row(row) if row is not None else None


def list_sources(conn: sqlite3.Connection) -> list[SourceRecord]:
    rows = conn.execute("SELECT * FROM sources ORDER BY id ASC").fetchall()
    return [_source_from_row(r) for r in rows]


def set_subtitle_offset(conn: sqlite3.Connection, *, source_id: str, offset: float, confidence: float | None = None) -> None:
    """Explicitly store a calculated sync offset. Never called
    automatically - only when the caller has decided to apply a computed
    SyncResult. The underlying subtitle_entries rows are never touched."""
    conn.execute(
        "UPDATE sources SET subtitle_offset = ?, offset_confidence = ? WHERE id = ?",
        (offset, confidence, source_id),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Subtitle entries
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IndexedSubtitleEntry:
    id: int
    source_id: str
    sequence: int
    start: float
    end: float
    text: str


def add_subtitle_entries(conn: sqlite3.Connection, *, source_id: str, entries: list) -> int:
    conn.executemany(
        'INSERT INTO subtitle_entries (source_id, sequence, start, "end", text) VALUES (?, ?, ?, ?, ?)',
        [(source_id, e.sequence, e.start, e.end, e.text) for e in entries],
    )
    conn.commit()
    return len(entries)


def get_subtitle_entries(conn: sqlite3.Connection, source_id: str) -> list[IndexedSubtitleEntry]:
    rows = conn.execute(
        'SELECT id, source_id, sequence, start, "end", text FROM subtitle_entries '
        'WHERE source_id = ? ORDER BY start ASC',
        (source_id,),
    ).fetchall()
    return [
        IndexedSubtitleEntry(id=r["id"], source_id=r["source_id"], sequence=r["sequence"],
                              start=r["start"], end=r["end"], text=r["text"])
        for r in rows
    ]


def get_subtitle_last_end_time(conn: sqlite3.Connection, source_id: str) -> Optional[float]:
    row = conn.execute(
        'SELECT MAX("end") AS last_end FROM subtitle_entries WHERE source_id = ?', (source_id,),
    ).fetchone()
    return row["last_end"] if row is not None else None


def _fts_query_from_keywords(keywords: list[str]) -> str:
    terms = [k.strip() for k in keywords if k.strip()]
    quoted = ['"{}"'.format(t.replace('"', '""')) for t in terms]
    return " OR ".join(quoted)


def search_subtitle_entries(
    conn: sqlite3.Connection, *, source_id: str, keywords: list[str], limit: int = 50,
) -> list[IndexedSubtitleEntry]:
    """Local Stage-1 keyword prefilter (FTS5), scoped to one source. Never
    the authoritative match - just narrows what gets built into context
    windows for the AI (see app/sync/context.py, app/sync/engine.py)."""
    if not keywords:
        return []
    fts_query = _fts_query_from_keywords(keywords)
    if not fts_query:
        return []

    rows = conn.execute(
        """
        SELECT se.id, se.source_id, se.sequence, se.start, se."end", se.text
        FROM subtitle_entries_fts fts
        JOIN subtitle_entries se ON se.id = fts.rowid
        WHERE fts.text MATCH ? AND se.source_id = ?
        ORDER BY bm25(subtitle_entries_fts)
        LIMIT ?
        """,
        (fts_query, source_id, limit),
    ).fetchall()
    return [
        IndexedSubtitleEntry(id=r["id"], source_id=r["source_id"], sequence=r["sequence"],
                              start=r["start"], end=r["end"], text=r["text"])
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Subtitle context windows
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContextWindowRecord:
    id: int
    source_id: str
    window_index: int
    start: float
    end: float
    text: str
    entry_ids: list[int]


def add_context_windows(conn: sqlite3.Connection, *, source_id: str, windows: list) -> int:
    """windows: list of app.sync.context.ContextWindow. Replaces any
    existing windows for this source (windows are cheap/deterministic to
    rebuild from subtitle_entries, unlike AI-derived data which is never
    silently discarded)."""
    conn.execute("DELETE FROM subtitle_context_windows WHERE source_id = ?", (source_id,))
    conn.executemany(
        'INSERT INTO subtitle_context_windows (source_id, window_index, start, "end", text, entry_ids) '
        'VALUES (?, ?, ?, ?, ?, ?)',
        [(source_id, w.window_index, w.start, w.end, w.text, json.dumps(w.entry_ids)) for w in windows],
    )
    conn.commit()
    return len(windows)


def get_context_windows(conn: sqlite3.Connection, source_id: str) -> list[ContextWindowRecord]:
    rows = conn.execute(
        'SELECT id, source_id, window_index, start, "end", text, entry_ids '
        'FROM subtitle_context_windows WHERE source_id = ? ORDER BY start ASC',
        (source_id,),
    ).fetchall()
    return [
        ContextWindowRecord(id=r["id"], source_id=r["source_id"], window_index=r["window_index"],
                             start=r["start"], end=r["end"], text=r["text"],
                             entry_ids=json.loads(r["entry_ids"]))
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Transcript documents
# ---------------------------------------------------------------------------

def set_transcript_document(conn: sqlite3.Connection, *, source_id: str, text: str) -> None:
    conn.execute(
        """
        INSERT INTO transcript_documents (source_id, text) VALUES (?, ?)
        ON CONFLICT(source_id) DO UPDATE SET text = excluded.text
        """,
        (source_id, text),
    )
    conn.commit()


def get_transcript_document(conn: sqlite3.Connection, source_id: str) -> Optional[str]:
    row = conn.execute("SELECT text FROM transcript_documents WHERE source_id = ?", (source_id,)).fetchone()
    return row["text"] if row is not None else None


# ---------------------------------------------------------------------------
# Narration beats
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NarrationBeatRecord:
    id: int
    beat_index: int
    narration: str


def replace_narration_beats(conn: sqlite3.Connection, beats: list[str]) -> list[NarrationBeatRecord]:
    """Wipes and re-inserts all narration beats, plus everything that
    depends on them (search_candidates, sync_runs, clips - via ON DELETE
    CASCADE). Used when narration.txt changes and beats need regenerating.
    Callers must not call this casually - it discards prior sync results."""
    conn.execute("DELETE FROM narration_beats")
    conn.commit()
    rows = [(i + 1, text) for i, text in enumerate(beats)]
    conn.executemany("INSERT INTO narration_beats (beat_index, narration) VALUES (?, ?)", rows)
    conn.commit()
    return get_narration_beats(conn)


def get_narration_beats(conn: sqlite3.Connection) -> list[NarrationBeatRecord]:
    rows = conn.execute("SELECT id, beat_index, narration FROM narration_beats ORDER BY beat_index ASC").fetchall()
    return [NarrationBeatRecord(id=r["id"], beat_index=r["beat_index"], narration=r["narration"]) for r in rows]


def has_narration_beats(conn: sqlite3.Connection) -> bool:
    row = conn.execute("SELECT 1 FROM narration_beats LIMIT 1").fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Search candidates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchCandidateRecord:
    id: int
    beat_id: int
    source_id: str
    candidate_index: int
    start: float
    end: float
    confidence: Optional[float]
    reason: Optional[str]
    status: str
    provider: Optional[str]
    model: Optional[str]


def clear_search_candidates(conn: sqlite3.Connection, *, beat_id: int, source_id: str) -> None:
    """Removes prior candidates for this (beat, source) pair before a
    fresh sync attempt - a re-run replaces, it doesn't accumulate stale
    rows alongside new ones."""
    conn.execute("DELETE FROM search_candidates WHERE beat_id = ? AND source_id = ?", (beat_id, source_id))
    conn.commit()


def add_search_candidates(
    conn: sqlite3.Connection, *, beat_id: int, source_id: str, candidates: list,
    provider: str, model: str,
) -> int:
    """candidates: list of app.ai.provider.SyncCandidate. status is
    computed per-candidate from its confidence (see
    app.sync.engine.classify_confidence) by the caller before this is
    invoked - this function just persists what it's given."""
    rows = [
        (beat_id, source_id, i + 1, c.start, c.end, c.confidence, c.reason, c.status, provider, model)
        for i, c in enumerate(candidates)
    ]
    conn.executemany(
        """
        INSERT INTO search_candidates
            (beat_id, source_id, candidate_index, start, "end", confidence, reason, status, provider, model)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def _candidate_from_row(r: sqlite3.Row) -> SearchCandidateRecord:
    return SearchCandidateRecord(
        id=r["id"], beat_id=r["beat_id"], source_id=r["source_id"], candidate_index=r["candidate_index"],
        start=r["start"], end=r["end"], confidence=r["confidence"], reason=r["reason"],
        status=r["status"], provider=r["provider"], model=r["model"],
    )


def get_search_candidates_for_beat(conn: sqlite3.Connection, beat_id: int) -> list[SearchCandidateRecord]:
    rows = conn.execute(
        'SELECT * FROM search_candidates WHERE beat_id = ? '
        'ORDER BY (confidence IS NULL) ASC, confidence DESC, candidate_index ASC',
        (beat_id,),
    ).fetchall()
    return [_candidate_from_row(r) for r in rows]


def get_all_search_candidates(conn: sqlite3.Connection) -> list[SearchCandidateRecord]:
    rows = conn.execute(
        "SELECT * FROM search_candidates ORDER BY beat_id ASC, (confidence IS NULL) ASC, confidence DESC"
    ).fetchall()
    return [_candidate_from_row(r) for r in rows]


def get_search_candidate(conn: sqlite3.Connection, candidate_id: int) -> Optional[SearchCandidateRecord]:
    row = conn.execute("SELECT * FROM search_candidates WHERE id = ?", (candidate_id,)).fetchone()
    return _candidate_from_row(row) if row is not None else None


def get_beat_status_summary(conn: sqlite3.Connection) -> dict:
    """{beat_id: best_status} - a beat's overall status is its best
    candidate status across all sources (matched > partial >
    low_confidence > unmatched > error > pending), matching how
    `check-match` should summarize coverage."""
    rank = {"matched": 0, "partial": 1, "low_confidence": 2, "unmatched": 3, "error": 4, "pending": 5}
    beats = get_narration_beats(conn)
    summary = {}
    for beat in beats:
        candidates = get_search_candidates_for_beat(conn, beat.id)
        if not candidates:
            summary[beat.id] = "unmatched"
            continue
        best = min(candidates, key=lambda c: rank.get(c.status, 99))
        summary[beat.id] = best.status
    return summary


# ---------------------------------------------------------------------------
# Clips
# ---------------------------------------------------------------------------

def add_clip(conn: sqlite3.Connection, *, candidate_id: int, output_path: str, export_start: float, export_end: float) -> int:
    cur = conn.execute(
        "INSERT INTO clips (candidate_id, output_path, export_start, export_end) VALUES (?, ?, ?, ?)",
        (candidate_id, output_path, export_start, export_end),
    )
    conn.commit()
    return cur.lastrowid


def get_clips_for_candidate(conn: sqlite3.Connection, candidate_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM clips WHERE candidate_id = ?", (candidate_id,)).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Sync run audit log
# ---------------------------------------------------------------------------

def add_sync_run(
    conn: sqlite3.Connection, *, beat_id: int, source_id: str, provider: str, model: str,
    status: str, candidate_count: int = 0, error_message: str | None = None,
) -> int:
    """Always inserts a new row - the audit log is append-only, never
    updated or overwritten, so history survives provider/model changes
    and repeated re-runs."""
    cur = conn.execute(
        """
        INSERT INTO sync_runs (beat_id, source_id, provider, model, status, candidate_count, error_message, finished_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """,
        (beat_id, source_id, provider, model, status, candidate_count, error_message),
    )
    conn.commit()
    return cur.lastrowid


def get_sync_runs_for_beat(conn: sqlite3.Connection, beat_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM sync_runs WHERE beat_id = ? ORDER BY id ASC", (beat_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def get_latest_sync_status(conn: sqlite3.Connection, *, beat_id: int, source_id: str) -> Optional[str]:
    # Ordered by id, not started_at: SQLite's datetime('now') only has
    # second resolution, so rapid successive sync attempts within the
    # same second would tie on started_at - id is monotonically
    # increasing with insertion order regardless.
    row = conn.execute(
        "SELECT status FROM sync_runs WHERE beat_id = ? AND source_id = ? ORDER BY id DESC LIMIT 1",
        (beat_id, source_id),
    ).fetchone()
    return row["status"] if row is not None else None
