from app.database import db
from app.subtitles.srt_parser import SubtitleEntry
from app.ai.provider import AIProvider, AIProviderError, SyncCandidate
from app.sync.engine import (
    sync_beats_against_sources,
    sync_beats_against_one_source,
    determine_beats_to_sync,
    classify_confidence,
    build_full_subtitle_context,
)


class FakeProvider(AIProvider):
    """Scriptable fake: responses keyed by beat narration substring
    (applied to every beat whose narration contains that substring), or a
    per-source exception. Tracks how many times synchronize_beats_batch
    was actually called, and with how many beats each time - this is what
    proves the request-count fix."""
    def __init__(self, responses=None, fail_for_source=None):
        self.responses = responses or {}
        self.fail_for_source = fail_for_source
        self.batch_calls = []  # list of (source_id, [beat_indices])

    def create_beats(self, narration):
        return [narration]

    def synchronize_beats_batch(self, beats, source_context, max_candidates_per_beat=3):
        self.batch_calls.append((source_context.source_id, [b.beat_index for b in beats]))
        if self.fail_for_source and source_context.source_id == self.fail_for_source:
            raise AIProviderError(f"simulated failure for {source_context.source_id}")

        results = {}
        for b in beats:
            matched = False
            for key, response in self.responses.items():
                if key in b.narration:
                    results[b.beat_index] = response
                    matched = True
                    break
            if not matched:
                results[b.beat_index] = []
        return results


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


# --- build_full_subtitle_context ---

def test_build_full_subtitle_context_includes_all_entries_with_timestamps():
    conn = _setup_single_source()
    entries = db.get_subtitle_entries(conn, "source_001")
    context = build_full_subtitle_context(entries)
    assert "[10.0s]" in context
    assert "Bram is trapped under the mast." in context
    conn.close()


def test_build_full_subtitle_context_chronological_order():
    entries_raw = [
        SubtitleEntry(sequence=1, start=50.0, end=52.0, text="Later line."),
        SubtitleEntry(sequence=2, start=5.0, end=7.0, text="Earlier line."),
    ]
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mp4", subtitles_path="/a.srt")
    db.add_subtitle_entries(conn, source_id="source_001", entries=entries_raw)
    entries = db.get_subtitle_entries(conn, "source_001")
    context = build_full_subtitle_context(entries)
    assert context.index("Earlier line.") < context.index("Later line.")
    conn.close()


# --- sync_beats_against_one_source: the core request-count fix ---

def test_sync_batches_all_beats_into_a_single_call():
    """The headline fix: N beats against one source must be exactly ONE
    provider call, not N calls."""
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, [
        "Bram is trapped.", "Something else.", "A third beat.",
    ])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={
        "Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="direct match")],
    })

    outcomes = sync_beats_against_one_source(
        conn, provider, beats=beats, source=source,
        provider_label="fake", model_label="v1",
    )

    assert len(provider.batch_calls) == 1  # exactly one API call
    assert provider.batch_calls[0][0] == "source_001"
    assert set(provider.batch_calls[0][1]) == {1, 2, 3}  # all 3 beats in that one call
    assert len(outcomes) == 3
    conn.close()


def test_sync_beats_against_sources_one_call_per_source_not_per_beat():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mp4", subtitles_path="/a.srt", duration=100.0)
    db.upsert_source(conn, source_id="source_002", name="B", video_path="/b.mp4", subtitles_path="/b.srt", duration=100.0)
    db.add_subtitle_entries(conn, source_id="source_001", entries=[
        SubtitleEntry(sequence=1, start=10.0, end=13.0, text="Bram is trapped."),
    ])
    db.add_subtitle_entries(conn, source_id="source_002", entries=[
        SubtitleEntry(sequence=1, start=50.0, end=53.0, text="Unrelated line."),
    ])
    db.replace_narration_beats(conn, ["Beat one.", "Beat two.", "Beat three.", "Beat four.", "Beat five."])

    provider = FakeProvider(responses={
        "one": [SyncCandidate(start=1.0, end=2.0, confidence=0.9, reason="x")],
    })
    outcomes = sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1")

    # 5 beats x 2 sources would be 10 calls the old way - must now be 2 (one per source)
    assert len(provider.batch_calls) == 2
    assert {c[0] for c in provider.batch_calls} == {"source_001", "source_002"}
    for _, beat_indices in provider.batch_calls:
        assert set(beat_indices) == {1, 2, 3, 4, 5}  # every beat in each source's single call
    assert len(outcomes) == 10  # 5 beats x 2 sources worth of outcomes, from only 2 API calls
    conn.close()


# --- always-provide-a-best-effort-guess behavior ---

def test_every_beat_gets_a_result_when_model_always_guesses():
    """With the new prompt instructing the model to always guess, a
    'weak but present' response should classify as low_confidence, not
    leave the beat unmatched."""
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Something with no real match."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={
        "Something": [SyncCandidate(start=10.0, end=13.0, confidence=0.15, reason="best available guess")],
    })
    outcomes = sync_beats_against_one_source(
        conn, provider, beats=beats, source=source, provider_label="fake", model_label="v1",
    )
    assert outcomes[0].status == "low_confidence"
    assert outcomes[0].candidate_count == 1  # NOT unmatched - a weak guess was still recorded
    conn.close()


def test_genuinely_empty_response_still_classified_unmatched():
    """If the model really does return nothing (e.g. empty subtitle
    context), that must still be representable - 'unmatched' isn't
    removed, just no longer the default outcome."""
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Nothing at all matches this."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={})  # falls through to [] for everything
    outcomes = sync_beats_against_one_source(
        conn, provider, beats=beats, source=source, provider_label="fake", model_label="v1",
    )
    assert outcomes[0].status == "unmatched"
    conn.close()


# --- provider error isolation (still holds under batching) ---

def test_provider_error_marks_every_beat_in_that_batch_as_error_not_crash():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Beat one.", "Beat two."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(fail_for_source="source_001")
    outcomes = sync_beats_against_one_source(
        conn, provider, beats=beats, source=source, provider_label="fake", model_label="v1",
    )
    assert len(outcomes) == 2
    assert all(o.status == "error" for o in outcomes)
    assert all(o.error is not None for o in outcomes)

    for beat in beats:
        runs = db.get_sync_runs_for_beat(conn, beat.id)
        assert len(runs) == 1
        assert runs[0]["status"] == "error"
    conn.close()


def test_multi_source_isolation_one_source_failing_does_not_affect_other():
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

    assert len(outcomes) == 2
    s1 = next(o for o in outcomes if o.source_id == "source_001")
    s2 = next(o for o in outcomes if o.source_id == "source_002")
    assert s1.status == "matched"
    assert s2.status == "error"

    summary = db.get_beat_status_summary(conn)
    assert summary[1] == "matched"  # best status across sources wins
    conn.close()


# --- re-run replaces, not accumulates (still holds under batching) ---

def test_rerun_replaces_candidates_not_accumulates():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Bram is trapped."])
    source = db.get_source(conn, "source_001")

    provider = FakeProvider(responses={
        "Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="match")],
    })
    sync_beats_against_one_source(conn, provider, beats=beats, source=source, provider_label="fake", model_label="v1")
    sync_beats_against_one_source(conn, provider, beats=beats, source=source, provider_label="fake", model_label="v1")

    stored = db.get_search_candidates_for_beat(conn, beats[0].id)
    assert len(stored) == 1  # re-run replaced, didn't duplicate

    runs = db.get_sync_runs_for_beat(conn, beats[0].id)
    assert len(runs) == 2  # audit log still accumulates across the two calls
    conn.close()


# --- determine_beats_to_sync (unchanged behavior) ---

def test_determine_beats_to_sync_all():
    conn = db.connect(":memory:")
    db.replace_narration_beats(conn, ["A", "B", "C"])
    assert len(determine_beats_to_sync(conn, mode="all")) == 3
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
    db.replace_narration_beats(conn, ["Bram is trapped.", "Nothing relevant."])

    provider = FakeProvider(responses={
        "Bram": [SyncCandidate(start=10.0, end=13.0, confidence=0.9, reason="match")],
    })
    sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1")
    calls_after_first_run = len(provider.batch_calls)

    sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1", mode="unmatched-only")
    new_calls = provider.batch_calls[calls_after_first_run:]

    # only the unmatched beat should have been in the re-sync's batch
    assert len(new_calls) == 1
    _, beat_indices = new_calls[0]
    assert beat_indices == [2]  # only the "Nothing relevant" beat (index 2)
    conn.close()


def test_sync_beats_against_sources_no_sources_returns_empty():
    conn = db.connect(":memory:")
    db.replace_narration_beats(conn, ["A beat."])
    provider = FakeProvider()
    outcomes = sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1")
    assert outcomes == []
    assert len(provider.batch_calls) == 0
    conn.close()


def test_sync_beats_against_sources_no_beats_returns_empty():
    conn = db.connect(":memory:")
    db.upsert_source(conn, source_id="source_001", name="A", video_path="/a.mp4", subtitles_path="/a.srt")
    provider = FakeProvider()
    outcomes = sync_beats_against_sources(conn, provider, provider_label="fake", model_label="v1")
    assert outcomes == []
    assert len(provider.batch_calls) == 0
    conn.close()


# --- candidates_per_beat setting + overlap resolution inside the engine ---

class ScriptedProvider(AIProvider):
    """Returns exactly what it was given per beat_index, and records the
    max_candidates_per_beat the engine asked for."""
    def __init__(self, per_beat):
        self.per_beat = per_beat
        self.requested = []

    def create_beats(self, narration):
        return [narration]

    def synchronize_beats_batch(self, beats, source_context, max_candidates_per_beat=3):
        self.requested.append(max_candidates_per_beat)
        return {b.beat_index: list(self.per_beat.get(b.beat_index, [])) for b in beats}


def _cand(start, end, confidence, reason="r"):
    return SyncCandidate(start=start, end=end, confidence=confidence, reason=reason)


def test_candidates_per_beat_caps_stored_candidates_keeping_the_best():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["One beat."])
    source = db.get_source(conn, "source_001")
    provider = ScriptedProvider({1: [
        _cand(0, 3, 0.2), _cand(10, 13, 0.9), _cand(20, 23, 0.6), _cand(30, 33, 0.4), _cand(40, 43, 0.3),
    ]})
    sync_beats_against_one_source(conn, provider, beats=beats, source=source,
                                  provider_label="f", model_label="m", candidates_per_beat=2)
    stored = db.get_search_candidates_for_beat(conn, beats[0].id)
    assert [c.confidence for c in stored] == [0.9, 0.6]
    conn.close()


def test_engine_asks_model_for_extra_candidates_as_overlap_headroom():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["One beat."])
    source = db.get_source(conn, "source_001")
    provider = ScriptedProvider({1: [_cand(0, 3, 0.9)]})
    sync_beats_against_one_source(conn, provider, beats=beats, source=source,
                                  provider_label="f", model_label="m", candidates_per_beat=2)
    assert provider.requested == [4]  # 2 wanted + 2 headroom
    conn.close()


def test_default_candidates_per_beat_is_three():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["One beat."])
    source = db.get_source(conn, "source_001")
    provider = ScriptedProvider({1: [_cand(i * 10, i * 10 + 3, 0.9 - i * 0.1) for i in range(5)]})
    sync_beats_against_one_source(conn, provider, beats=beats, source=source,
                                  provider_label="f", model_label="m")
    assert len(db.get_search_candidates_for_beat(conn, beats[0].id)) == 3
    conn.close()


def test_engine_resolves_overlap_between_beats_stronger_match_keeps_footage():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Beat one.", "Beat two."])
    source = db.get_source(conn, "source_001")
    provider = ScriptedProvider({
        1: [_cand(10, 15, 0.5), _cand(60, 65, 0.4)],   # overlaps beat 2's strong match
        2: [_cand(12, 18, 0.95)],
    })
    sync_beats_against_one_source(conn, provider, beats=beats, source=source,
                                  provider_label="f", model_label="m", candidates_per_beat=1)
    b1 = db.get_search_candidates_for_beat(conn, beats[0].id)
    b2 = db.get_search_candidates_for_beat(conn, beats[1].id)
    assert [(c.start, c.end) for c in b2] == [(12, 18)]
    assert [(c.start, c.end) for c in b1] == [(60, 65)]   # switched to a different candidate
    conn.close()


def test_every_beat_still_gets_a_candidate_when_all_footage_collides():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Beat one.", "Beat two."])
    source = db.get_source(conn, "source_001")
    provider = ScriptedProvider({1: [_cand(10, 20, 0.9)], 2: [_cand(10, 20, 0.8)]})
    outcomes = sync_beats_against_one_source(conn, provider, beats=beats, source=source,
                                             provider_label="f", model_label="m")
    assert all(o.candidate_count >= 1 for o in outcomes)
    conn.close()


def test_partial_resync_does_not_collide_with_other_beats_existing_clips():
    conn = _setup_single_source()
    beats = db.replace_narration_beats(conn, ["Beat one.", "Beat two."])
    source = db.get_source(conn, "source_001")

    first = ScriptedProvider({1: [_cand(10, 15, 0.9)], 2: [_cand(40, 45, 0.2)]})
    sync_beats_against_one_source(conn, first, beats=beats, source=source, provider_label="f", model_label="m")

    # Re-sync ONLY beat 2; the model now (wrongly) offers footage beat 1 already holds.
    second = ScriptedProvider({2: [_cand(11, 16, 0.9), _cand(70, 75, 0.5)]})
    sync_beats_against_one_source(conn, second, beats=[beats[1]], source=source,
                                  provider_label="f", model_label="m", candidates_per_beat=1)

    assert [(c.start, c.end) for c in db.get_search_candidates_for_beat(conn, beats[0].id)] == [(10, 15)]
    assert [(c.start, c.end) for c in db.get_search_candidates_for_beat(conn, beats[1].id)] == [(70, 75)]
    conn.close()
