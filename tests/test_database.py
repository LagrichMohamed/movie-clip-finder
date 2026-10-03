from app.database import db
from app.subtitles.srt_parser import SubtitleEntry


def _sample_entries():
    return [
        SubtitleEntry(sequence=1, start=2472.3, end=2475.1, text="You can't stay here."),
        SubtitleEntry(sequence=2, start=2475.5, end=2478.7, text="It's too dangerous."),
        SubtitleEntry(sequence=3, start=2521.0, end=2524.25, text="Mara, watch out for Bram!"),
    ]


class _FakeCandidate:
    def __init__(self, start, end, confidence, reason, status):
        self.start, self.end = start, end
        self.confidence, self.reason, self.status = confidence, reason, status


# --- schema / connection ---

def test_connect_initializes_full_schema():
    conn = db.connect(":memory:")
    tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    for expected in ("sources", "subtitle_entries", "subtitle_context_windows",
                      "transcript_documents", "narration_beats", "search_candidates",
                      "clips", "sync_runs"):
        assert expected in tables, f"missing table: {expected}"
    conn.close()


def test_open_db_context_manager_closes_connection():
    with db.open_db(":memory:") as conn:
        db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    import sqlite3
    try:
        conn.execute("SELECT 1")
        assert False, "expected connection to be closed"
    except sqlite3.ProgrammingError:
        pass


# --- sources ---

def test_upsert_source_insert_and_update():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt", duration=100.0)
    s = db.get_source(conn, "source_001")
    assert s.name == "A" and s.duration == 100.0

    db.upsert_source(conn, source_id="source_001", name="A renamed", video_path="/a.mkv", subtitles_path="/a.srt", duration=200.0)
    s2 = db.get_source(conn, "source_001")
    assert s2.name == "A renamed" and s2.duration == 200.0
    assert len(db.list_sources(conn)) == 1  # upsert, not duplicate insert
    conn.close()


def test_get_source_missing_returns_none():
    conn = db.connect(":memory:")
    assert db.get_source(conn, "source_999") is None
    conn.close()


def test_list_sources_ordered_by_id():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_002", name="B", video_path="/b.mkv", subtitles_path="/b.srt")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    ids = [s.id for s in db.list_sources(conn)]
    assert ids == ["source_001", "source_002"]
    conn.close()


def test_set_subtitle_offset_updates_source_not_entries():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.add_subtitle_entries(conn, source_id="source_001", entries=_sample_entries())

    before = db.get_subtitle_entries(conn, "source_001")
    db.set_subtitle_offset(conn, source_id="source_001", offset=1.82, confidence=0.94)
    after = db.get_subtitle_entries(conn, "source_001")

    s = db.get_source(conn, "source_001")
    assert s.subtitle_offset == 1.82 and s.offset_confidence == 0.94
    assert [e.start for e in before] == [e.start for e in after]  # raw entries untouched
    conn.close()


# --- subtitle entries / FTS ---

def test_add_and_get_subtitle_entries_ordered_by_start():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    count = db.add_subtitle_entries(conn, source_id="source_001", entries=_sample_entries())
    assert count == 3
    entries = db.get_subtitle_entries(conn, "source_001")
    assert len(entries) == 3
    assert entries[0].start < entries[1].start < entries[2].start
    conn.close()


def test_search_subtitle_entries_scoped_per_source():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.upsert_source(conn, source_id="source_002", name="B", video_path="/b.mkv", subtitles_path="/b.srt")
    db.add_subtitle_entries(conn, source_id="source_001", entries=_sample_entries())
    db.add_subtitle_entries(conn, source_id="source_002", entries=[
        SubtitleEntry(sequence=1, start=1.0, end=2.0, text="Bram appears in movie two also."),
    ])

    r1 = db.search_subtitle_entries(conn, source_id="source_001", keywords=["Bram"])
    r2 = db.search_subtitle_entries(conn, source_id="source_002", keywords=["Bram"])
    assert len(r1) == 1 and len(r2) == 1
    assert r1[0].source_id == "source_001"
    assert r2[0].source_id == "source_002"
    conn.close()


def test_search_subtitle_entries_empty_keywords():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.add_subtitle_entries(conn, source_id="source_001", entries=_sample_entries())
    assert db.search_subtitle_entries(conn, source_id="source_001", keywords=[]) == []
    conn.close()


def test_get_subtitle_last_end_time():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.add_subtitle_entries(conn, source_id="source_001", entries=_sample_entries())
    assert db.get_subtitle_last_end_time(conn, "source_001") == 2524.25
    conn.close()


# --- context windows ---

def test_add_and_get_context_windows():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")

    from app.sync.context import ContextWindow
    windows = [
        ContextWindow(window_index=1, start=0.0, end=12.0, text="[0.0] hi", entry_ids=[1, 2]),
        ContextWindow(window_index=2, start=6.0, end=18.0, text="[6.0] there", entry_ids=[2, 3]),
    ]
    count = db.add_context_windows(conn, source_id="source_001", windows=windows)
    assert count == 2

    retrieved = db.get_context_windows(conn, "source_001")
    assert len(retrieved) == 2
    assert retrieved[0].entry_ids == [1, 2]
    conn.close()


def test_add_context_windows_replaces_prior_windows():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    from app.sync.context import ContextWindow
    db.add_context_windows(conn, source_id="source_001", windows=[
        ContextWindow(window_index=1, start=0.0, end=12.0, text="old", entry_ids=[1]),
    ])
    db.add_context_windows(conn, source_id="source_001", windows=[
        ContextWindow(window_index=1, start=0.0, end=12.0, text="new", entry_ids=[1, 2]),
    ])
    retrieved = db.get_context_windows(conn, "source_001")
    assert len(retrieved) == 1
    assert retrieved[0].text == "new"
    conn.close()


# --- transcript documents ---

def test_set_and_get_transcript_document():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.set_transcript_document(conn, source_id="source_001", text="EXT. HARBOUR - DAY\nMara kneels.")
    assert db.get_transcript_document(conn, "source_001").startswith("EXT.")
    conn.close()


def test_transcript_document_missing_returns_none():
    conn = db.connect(":memory:")
    assert db.get_transcript_document(conn, "source_001") is None
    conn.close()


def test_set_transcript_document_upserts():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.set_transcript_document(conn, source_id="source_001", text="v1")
    db.set_transcript_document(conn, source_id="source_001", text="v2")
    assert db.get_transcript_document(conn, "source_001") == "v2"
    conn.close()


# --- narration beats ---

def test_replace_narration_beats():
    conn = db.connect(":memory:")
    beats = db.replace_narration_beats(conn, ["First beat.", "Second beat."])
    assert len(beats) == 2
    assert beats[0].beat_index == 1
    assert beats[1].narration == "Second beat."
    conn.close()


def test_replace_narration_beats_wipes_prior_beats():
    conn = db.connect(":memory:")
    db.replace_narration_beats(conn, ["A", "B", "C"])
    new_beats = db.replace_narration_beats(conn, ["X", "Y"])
    assert len(new_beats) == 2
    assert [b.narration for b in db.get_narration_beats(conn)] == ["X", "Y"]
    conn.close()


def test_replace_narration_beats_cascades_to_candidates():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])
    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_001",
                              candidates=[_FakeCandidate(1.0, 2.0, 0.9, "x", "matched")],
                              provider="gemini", model="m")
    assert len(db.get_all_search_candidates(conn)) == 1

    db.replace_narration_beats(conn, ["New beat."])
    assert len(db.get_all_search_candidates(conn)) == 0  # cascaded away with the old beat
    conn.close()


def test_has_narration_beats():
    conn = db.connect(":memory:")
    assert db.has_narration_beats(conn) is False
    db.replace_narration_beats(conn, ["A beat."])
    assert db.has_narration_beats(conn) is True
    conn.close()


# --- search candidates ---

def test_add_and_get_search_candidates_sorted_by_confidence():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])

    candidates = [
        _FakeCandidate(1.0, 2.0, 0.5, "low", "low_confidence"),
        _FakeCandidate(3.0, 4.0, 0.95, "high", "matched"),
        _FakeCandidate(5.0, 6.0, None, "unknown", "error"),
    ]
    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_001",
                              candidates=candidates, provider="gemini", model="m")

    retrieved = db.get_search_candidates_for_beat(conn, beats[0].id)
    assert len(retrieved) == 3
    # highest confidence first, nulls last
    assert retrieved[0].confidence == 0.95
    assert retrieved[1].confidence == 0.5
    assert retrieved[2].confidence is None
    conn.close()


def test_clear_search_candidates_only_affects_that_beat_source_pair():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.upsert_source(conn, source_id="source_002", name="B", video_path="/b.mkv", subtitles_path="/b.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])

    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_001",
                              candidates=[_FakeCandidate(1.0, 2.0, 0.9, "x", "matched")],
                              provider="gemini", model="m")
    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_002",
                              candidates=[_FakeCandidate(1.0, 2.0, 0.9, "x", "matched")],
                              provider="gemini", model="m")

    db.clear_search_candidates(conn, beat_id=beats[0].id, source_id="source_001")
    remaining = db.get_search_candidates_for_beat(conn, beats[0].id)
    assert len(remaining) == 1
    assert remaining[0].source_id == "source_002"
    conn.close()


def test_get_beat_status_summary_picks_best_status_across_sources():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    db.upsert_source(conn, source_id="source_002", name="B", video_path="/b.mkv", subtitles_path="/b.srt")
    beats = db.replace_narration_beats(conn, ["Beat one.", "Beat two."])

    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_001",
                              candidates=[_FakeCandidate(1.0, 2.0, 0.3, "x", "low_confidence")],
                              provider="gemini", model="m")
    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_002",
                              candidates=[_FakeCandidate(1.0, 2.0, 0.9, "x", "matched")],
                              provider="gemini", model="m")
    # beat two: no candidates at all

    summary = db.get_beat_status_summary(conn)
    assert summary[beats[0].id] == "matched"  # best of low_confidence/matched across sources
    assert summary[beats[1].id] == "unmatched"
    conn.close()


# --- clips ---

def test_add_and_get_clips():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])
    db.add_search_candidates(conn, beat_id=beats[0].id, source_id="source_001",
                              candidates=[_FakeCandidate(1.0, 2.0, 0.9, "x", "matched")],
                              provider="gemini", model="m")
    candidate = db.get_search_candidates_for_beat(conn, beats[0].id)[0]

    db.add_clip(conn, candidate_id=candidate.id, output_path="clips/beat_001/source_001_candidate_001.mp4",
                export_start=0.0, export_end=3.0)
    clips = db.get_clips_for_candidate(conn, candidate.id)
    assert len(clips) == 1
    assert clips[0]["export_end"] == 3.0
    conn.close()


# --- sync run audit log ---

def test_sync_runs_append_only_never_overwritten():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])

    db.add_sync_run(conn, beat_id=beats[0].id, source_id="source_001", provider="gemini",
                     model="gemini-3.8-flash", status="unmatched", candidate_count=0)
    db.add_sync_run(conn, beat_id=beats[0].id, source_id="source_001", provider="gemini",
                     model="gemini-3.8-flash", status="matched", candidate_count=1)

    runs = db.get_sync_runs_for_beat(conn, beats[0].id)
    assert len(runs) == 2
    assert runs[0]["status"] == "unmatched"
    assert runs[1]["status"] == "matched"
    conn.close()


def test_get_latest_sync_status():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])

    assert db.get_latest_sync_status(conn, beat_id=beats[0].id, source_id="source_001") is None

    db.add_sync_run(conn, beat_id=beats[0].id, source_id="source_001", provider="gemini",
                     model="m", status="error", candidate_count=0, error_message="boom")
    db.add_sync_run(conn, beat_id=beats[0].id, source_id="source_001", provider="gemini",
                     model="m", status="matched", candidate_count=1)

    assert db.get_latest_sync_status(conn, beat_id=beats[0].id, source_id="source_001") == "matched"
    conn.close()


def test_sync_run_error_message_recorded():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mkv", subtitles_path="/a.srt")
    beats = db.replace_narration_beats(conn, ["Beat one."])
    db.add_sync_run(conn, beat_id=beats[0].id, source_id="source_001", provider="gemini",
                     model="m", status="error", candidate_count=0, error_message="rate limited")
    runs = db.get_sync_runs_for_beat(conn, beats[0].id)
    assert runs[0]["error_message"] == "rate limited"
    conn.close()
