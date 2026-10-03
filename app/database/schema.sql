-- Schema for the multi-source design (docs/ARCHITECTURE.md). One SQLite
-- file per project (projects/<name>/analysis/project.db) - not a shared
-- --db path across projects like the earlier single-movie design.
--
-- All timestamps are stored as REAL seconds, never as formatted strings.

PRAGMA foreign_keys = ON;

-- One row per registered source, mirroring its source.yaml (the human-
-- editable file is the source of truth; this table exists so SQL joins/
-- queries are possible). id is the folder name ('source_001'), not an
-- autoincrement integer, since that's how sources are addressed
-- everywhere else (CLI, file paths, clip names).
CREATE TABLE IF NOT EXISTS sources (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    video_path           TEXT NOT NULL,
    subtitles_path       TEXT NOT NULL,
    subtitles_language   TEXT NOT NULL DEFAULT 'en',
    transcript_path      TEXT,
    transcript_language  TEXT,
    duration             REAL,
    fps                  REAL,
    width                INTEGER,
    height               INTEGER,
    subtitle_offset      REAL NOT NULL DEFAULT 0.0,  -- sync correction; never applied silently
    offset_confidence    REAL,
    created_at           TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS subtitle_entries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id   TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    sequence    INTEGER NOT NULL,
    start       REAL NOT NULL,
    "end"       REAL NOT NULL,
    text        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_subtitle_entries_source ON subtitle_entries(source_id);
CREATE INDEX IF NOT EXISTS idx_subtitle_entries_source_start ON subtitle_entries(source_id, start);

-- Local keyword prefilter (Stage 1) used to narrow what gets sent to the
-- AI for synchronization - never the authoritative match, just bounds
-- the request size/cost (narrow the text sent to the model
-- where practical).
CREATE VIRTUAL TABLE IF NOT EXISTS subtitle_entries_fts USING fts5(
    text,
    content='subtitle_entries',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS subtitle_entries_ai AFTER INSERT ON subtitle_entries BEGIN
    INSERT INTO subtitle_entries_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS subtitle_entries_ad AFTER DELETE ON subtitle_entries BEGIN
    INSERT INTO subtitle_entries_fts(subtitle_entries_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS subtitle_entries_au AFTER UPDATE ON subtitle_entries BEGIN
    INSERT INTO subtitle_entries_fts(subtitle_entries_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
    INSERT INTO subtitle_entries_fts(rowid, text) VALUES (new.id, new.text);
END;

-- Overlapping windows built from subtitle_entries (window_seconds /
-- overlap_seconds, configured per-project) - the unit of subtitle
-- context actually sent to the AI for synchronize_beat, per docs/ARCHITECTURE.md's
-- "Subtitle context windows" section.
CREATE TABLE IF NOT EXISTS subtitle_context_windows (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id    TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    window_index INTEGER NOT NULL,
    start        REAL NOT NULL,
    "end"        REAL NOT NULL,
    text         TEXT NOT NULL,   -- subtitle lines in this window, each prefixed with its own timestamp
    entry_ids    TEXT NOT NULL    -- JSON list of subtitle_entries.id included in this window
);

CREATE INDEX IF NOT EXISTS idx_context_windows_source_start ON subtitle_context_windows(source_id, start);

-- Transcript text is semantic evidence only - no local timestamp
-- assignment (the design does not require timestamping
-- transcript scenes; the AI cross-references it against the subtitle
-- context window for the same beat).
CREATE TABLE IF NOT EXISTS transcript_documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id   TEXT NOT NULL UNIQUE REFERENCES sources(id) ON DELETE CASCADE,
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS narration_beats (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    beat_index  INTEGER NOT NULL UNIQUE,
    narration   TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per candidate timestamp range returned for a (beat, source)
-- pair. status mirrors the synchronization states:
-- pending | matched | partial | low_confidence | unmatched | error.
CREATE TABLE IF NOT EXISTS search_candidates (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    beat_id         INTEGER NOT NULL REFERENCES narration_beats(id) ON DELETE CASCADE,
    source_id       TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    candidate_index INTEGER NOT NULL,
    start           REAL NOT NULL,
    "end"           REAL NOT NULL,
    confidence      REAL,
    reason          TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    provider        TEXT,
    model           TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_search_candidates_beat ON search_candidates(beat_id);
CREATE INDEX IF NOT EXISTS idx_search_candidates_beat_source ON search_candidates(beat_id, source_id);

CREATE TABLE IF NOT EXISTS clips (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES search_candidates(id) ON DELETE CASCADE,
    output_path  TEXT NOT NULL,
    export_start REAL NOT NULL,
    export_end   REAL NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Audit log: every synchronize_beat attempt, one row per (beat, source)
-- per run, NEVER overwritten. This is how "sync --unmatched-only" and
-- friends know what's already been tried, and preserves history across
-- provider/model changes (kept across runs, never
-- silently overwritten).
CREATE TABLE IF NOT EXISTS sync_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    beat_id         INTEGER NOT NULL REFERENCES narration_beats(id) ON DELETE CASCADE,
    source_id       TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    provider        TEXT NOT NULL,
    model           TEXT NOT NULL,
    status          TEXT NOT NULL,
    candidate_count INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    started_at      TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at     TEXT
);

CREATE INDEX IF NOT EXISTS idx_sync_runs_beat_source ON sync_runs(beat_id, source_id);
