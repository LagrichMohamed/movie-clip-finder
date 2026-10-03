from app.database import db
from app.subtitles.srt_parser import SubtitleEntry
from app.ai.provider import AIProvider, AIProviderError, SyncCandidate
from app.sync.engine import (
    sync_beats_against_sources,
    sync_beat_against_source,
    determine_beats_to_sync,
    derive_keywords,
    classify_confidence,
    ensure_context_windows,
    _select_context_windows,
)


class FakeProvider(AIProvider):
    """Scriptable fake: responses keyed by beat narration substring, or a
    per-source exception."""
    def __init__(self, responses=None, fail_for_source=None):
        self.responses = responses or {}
        self.fail_for_source = fail_for_source
        self.calls = []

    def create_beats(self, narration):
        return [narration]

    def synchronize_beat(self, beat, source_context):
        self.calls.append((beat.narration, source_context.source_id))
        if self.fail_for_source and source_context.source_id == self.fail_for_source:
            raise AIProviderError(f"simulated failure for {source_context.source_id}")
        for key, response in self.responses.items():
            if key in beat.narration:
                return response
        return []


def _setup_single_source(duration=100.0):
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="Movie A", video_path="/a.mp4",
                      subtitles_path="/a.srt", duration=duration)
    db.add_subtitle_entries(conn, source_id="source_001", entries=[
        SubtitleEntry(sequence=1, start=10.0, end=13.0, text="Bram is trapped under the mast."),
    ])
    return conn


# --- classify_confidence ---

def test_classify_confidence_matched():
    assert classify_confidence(0.9) == "matched"
    assert classify_confidence(0.75) == "matched"


def test_classify_confidence_partial():
    assert classify_confidence(0.5) == "partial"
    assert classify_confidence(0.4) == "partial"


def test_classify_confidence_low():
    assert classify_confidence(0.1) == "low_confidence"
    assert classify_confidence(0.0) == "low_confidence"


# --- derive_keywords ---

def test_derive_keywords_drops_stopwords_and_short_words():
    keywords = derive_keywords("He approaches the lighthouse and sees it.")
    assert "the" not in keywords
    assert "and" not in keywords
    assert "approaches" in keywords
    assert "lighthouse" in keywords


def test_derive_keywords_keeps_capitalized_proper_nouns():
    keywords = derive_keywords("Mara and Bram fly together.")
    assert "mara" in keywords
    assert "bram" in keywords


def test_derive_keywords_deduplicates():
    keywords = derive_keywords("Lighthouse lighthouse lighthouse everywhere.")
    assert keywords.count("lighthouse") == 1


def test_derive_keywords_respects_max():
    long_narration = " ".join(f"Distinctword{i}" for i in range(20))
    keywords = derive_keywords(long_narration, max_keywords=5)
    assert len(keywords) <= 5


# --- ensure_context_windows ---

def test_ensure_context_windows_builds_once():
    conn = _setup_single_source()
    count1 = ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    assert count1 > 0
    count2 = ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    assert count2 == 0  # already built, no-op
    conn.close()


def test_ensure_context_windows_force_rebuild():
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    count = ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0, force_rebuild=True)
    assert count > 0
    conn.close()


# --- _select_context_windows fallback tiers ---

def test_select_context_windows_keyword_match():
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    windows, method = _select_context_windows(
        conn, source_id="source_001", narration="Bram is trapped somewhere.",
        beat_index=1, total_beats=1,
    )
    assert method == "keyword"
    assert len(windows) >= 1


def test_select_context_windows_falls_back_to_chronology():
    conn = _setup_single_source(duration=100.0)
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    # narration shares no keywords with the only subtitle line
    windows, method = _select_context_windows(
        conn, source_id="source_001", narration="Completely different unrelated words here.",
        beat_index=1, total_beats=1,
    )
    assert method == "chronology"
    assert len(windows) >= 1  # still returns something, never nothing


def test_select_context_windows_no_windows_at_all():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mp4", subtitles_path="/a.srt")
    # no subtitle entries, no windows built
    windows, method = _select_context_windows(
        conn, source_id="source_001", narration="Anything.", beat_index=1, total_beats=1,
    )
    assert windows == []
    assert method == "no_windows"
    conn.close()


# --- sync_beat_against_source ---

def test_sync_beat_against_source_matched():
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    beats = db.replace_narration_beats(conn, ["Bram is trapped."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={
        "Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="direct match")],
    })

    outcome = sync_beat_against_source(
        conn, provider, beat=beats[0], source=source,
        provider_label="fake", model_label="v1", total_beats=1,
    )
    assert outcome.status == "matched"
    assert outcome.candidate_count == 1

    stored = db.get_search_candidates_for_beat(conn, beats[0].id)
    assert len(stored) == 1
    assert stored[0].status == "matched"
    conn.close()


def test_sync_beat_against_source_provider_error_isolated():
    """A provider failure must be recorded, not raised - and must not
    prevent the caller from continuing with other sources/beats."""
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    beats = db.replace_narration_beats(conn, ["Anything."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(fail_for_source="source_001")
    outcome = sync_beat_against_source(
        conn, provider, beat=beats[0], source=source,
        provider_label="fake", model_label="v1", total_beats=1,
    )
    assert outcome.status == "error"
    assert outcome.error is not None

    runs = db.get_sync_runs_for_beat(conn, beats[0].id)
    assert len(runs) == 1
    assert runs[0]["status"] == "error"
    assert runs[0]["error_message"] is not None
    conn.close()


def test_sync_beat_against_source_unmatched_when_zero_candidates():
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    beats = db.replace_narration_beats(conn, ["Nothing relevant here."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={})  # returns [] for everything
    outcome = sync_beat_against_source(
        conn, provider, beat=beats[0], source=source,
        provider_label="fake", model_label="v1", total_beats=1,
    )
    assert outcome.status == "unmatched"
    assert outcome.error is None  # honest empty result, not an error
    conn.close()


def test_sync_beat_against_source_rerun_replaces_not_accumulates():
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    beats = db.replace_narration_beats(conn, ["Bram is trapped."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={
        "Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="match")],
    })
    sync_beat_against_source(conn, provider, beat=beats[0], source=source,
                              provider_label="fake", model_label="v1", total_beats=1)
    sync_beat_against_source(conn, provider, beat=beats[0], source=source,
                              provider_label="fake", model_label="v1", total_beats=1)

    stored = db.get_search_candidates_for_beat(conn, beats[0].id)
    assert len(stored) == 1  # re-run replaced, didn't duplicate

    # but the audit log DOES accumulate - two attempts, two rows
    runs = db.get_sync_runs_for_beat(conn, beats[0].id)
    assert len(runs) == 2
    conn.close()


# --- multi-source orchestration + isolation guarantee ---

def test_sync_beats_against_sources_multi_source_isolation():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mp4", subtitles_path="/a.srt", duration=100.0)
    db.upsert_source(conn, source_id="source_002", name="B", video_path="/b.mp4", subtitles_path="/b.srt", duration=100.0)
    db.add_subtitle_entries(conn, source_id="source_001", entries=[
        SubtitleEntry(sequence=1, start=10.0, end=13.0, text="Bram is trapped under the mast."),
    ])
    db.add_subtitle_entries(conn, source_id="source_002", entries=[
        SubtitleEntry(sequence=1, start=50.0, end=53.0, text="Unrelated line."),
    ])
    db.replace_narration_beats(conn, ["Bram is trapped."])

    provider = FakeProvider(
        responses={"Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="match")]},
        fail_for_source="source_002",
    )
    outcomes = sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1")

    assert len(outcomes) == 2  # one outcome per source, batch didn't abort
    s1 = next(o for o in outcomes if o.source_id == "source_001")
    s2 = next(o for o in outcomes if o.source_id == "source_002")
    assert s1.status == "matched"
    assert s2.status == "error"

    summary = db.get_beat_status_summary(conn)
    assert summary[1] == "matched"  # best status across sources wins
    conn.close()


def test_determine_beats_to_sync_all():
    conn = db.connect(":memory:")
    db.replace_narration_beats(conn, ["A", "B", "C"])
    beats = determine_beats_to_sync(conn, mode="all")
    assert len(beats) == 3
    conn.close()


def test_determine_beats_to_sync_specific_beat_id_overrides_mode():
    conn = db.connect(":memory:")
    all_beats = db.replace_narration_beats(conn, ["A", "B", "C"])
    beats = determine_beats_to_sync(conn, mode="all", beat_id=all_beats[1].id)
    assert len(beats) == 1
    assert beats[0].id == all_beats[1].id
    conn.close()


def test_determine_beats_to_sync_unknown_mode_raises():
    conn = db.connect(":memory:")
    db.replace_narration_beats(conn, ["A"])
    try:
        determine_beats_to_sync(conn, mode="bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass
    conn.close()


def test_sync_beats_against_sources_unmatched_only_skips_matched_beats():
    conn = _setup_single_source()
    ensure_context_windows(conn, source_id="source_001", window_seconds=12.0, overlap_seconds=6.0)
    db.replace_narration_beats(conn, ["Bram is trapped.", "Nothing relevant."])

    provider = FakeProvider(responses={
        "Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="match")],
    })
    sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1")
    calls_after_first_run = len(provider.calls)

    sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1", mode="unmatched-only")
    new_calls = provider.calls[calls_after_first_run:]

    # only the unmatched beat should have been re-synced
    assert all("Nothing relevant" in narration for narration, _ in new_calls)
    conn.close()
