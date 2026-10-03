"""
Synchronization engine (docs/ARCHITECTURE.md): orchestrates the
narration-beat -> per-source AI-driven timestamp matching pipeline.

For each (beat, source) pair:
    1. Local Stage-1 keyword prefilter (FTS on subtitle_entries) narrows
       which subtitle context window(s) to send - it never decides the
       answer itself, just bounds request size/cost.
    2. If the prefilter finds nothing (common when narration paraphrases
       dialogue heavily, sharing no keywords), fall back to the window(s)
       nearest the beat's proportional expected position in the source's
       timeline (the design: "narration normally progresses forward
       through a source"). If duration is unknown too, fall back to the
       first few windows chronologically. Always SOME context is sent
       rather than silently skipping the AI call - but every fallback
       stays a local, non-ML heuristic; the AI still makes the actual
       decision, including returning zero candidates if nothing fits.
    3. Optionally include the source's transcript (semantic evidence
       only - the AI must ground every timestamp in the subtitle
       context, never invent one from transcript text).
    4. Call AIProvider.synchronize_beat(beat, source_context).
    5. Classify each returned candidate's confidence into a status.
    6. Persist candidates + append a sync_runs audit row - ALWAYS, even
       on zero candidates or a provider error. A provider failure for one
       (beat, source) pair is recorded and the run continues - it must
       never crash the whole batch (AGENTS.md's isolation-guarantee rule,
      ).
"""
from __future__ import annotations

from dataclasses import dataclass

from app.ai.provider import AIProvider, AIProviderError, Beat as AIBeat, SourceContext, SyncCandidate
from app.database import db
from app.sync.context import build_context_windows

MAX_CONTEXT_WINDOWS = 3
MATCHED_THRESHOLD = 0.75
PARTIAL_THRESHOLD = 0.4

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "to", "of",
    "in", "on", "at", "for", "with", "his", "her", "he", "she", "it", "they",
    "them", "that", "this", "as", "by", "be", "has", "have", "had", "from",
})


def classify_confidence(confidence: float) -> str:
    """Maps a single candidate's confidence to a status. 'unmatched' is
    NOT produced here - it only applies to a (beat, source) pair with
    zero candidates at all, decided by the caller."""
    if confidence >= MATCHED_THRESHOLD:
        return "matched"
    if confidence >= PARTIAL_THRESHOLD:
        return "partial"
    return "low_confidence"


_STATUS_RANK = {"matched": 0, "partial": 1, "low_confidence": 2, "unmatched": 3, "error": 4}


def _overall_status(statuses: list[str]) -> str:
    if not statuses:
        return "unmatched"
    return min(statuses, key=lambda s: _STATUS_RANK.get(s, 99))


def derive_keywords(narration: str, *, min_word_len: int = 4, max_keywords: int = 8) -> list[str]:
    """Cheap, local, non-ML keyword extraction from a beat's narration
    text, for the Stage-1 FTS prefilter. Not a replacement for the AI's
    own semantic judgment - just narrows what gets built into context."""
    words = [w.strip(".,!?;:\"'").lower() for w in narration.split()]
    candidates = []
    seen = set()
    for original, lowered in zip(narration.split(), words):
        if not lowered or lowered in _STOPWORDS:
            continue
        if lowered in seen:
            continue
        if len(lowered) >= min_word_len or original[:1].isupper():
            seen.add(lowered)
            candidates.append(lowered)
    return candidates[:max_keywords]


def ensure_context_windows(
    conn, *, source_id: str, window_seconds: float, overlap_seconds: float, force_rebuild: bool = False,
) -> int:
    """Builds and stores context windows for a source if it doesn't have
    any yet (or if force_rebuild=True). Safe/cheap to call before every
    sync run - a no-op when windows already exist."""
    if not force_rebuild and db.get_context_windows(conn, source_id):
        return 0
    entries = db.get_subtitle_entries(conn, source_id)
    windows = build_context_windows(entries, window_seconds=window_seconds, overlap_seconds=overlap_seconds)
    return db.add_context_windows(conn, source_id=source_id, windows=windows)


def _select_context_windows(
    conn, *, source_id: str, narration: str, beat_index: int, total_beats: int,
    max_windows: int = MAX_CONTEXT_WINDOWS,
):
    """Three-tier fallback, cheapest/most-precise first:
      1. Keyword prefilter (FTS) -> windows overlapping the matches.
      2. Proportional chronological position -> nearest windows.
      3. First few windows, arbitrarily but deterministically.
    Returns (windows, method_used) - method_used is recorded nowhere yet
    but useful for debugging/inspect output."""
    windows = db.get_context_windows(conn, source_id)
    if not windows:
        return [], "no_windows"

    keywords = derive_keywords(narration)
    if keywords:
        matched_entries = db.search_subtitle_entries(conn, source_id=source_id, keywords=keywords, limit=50)
        matched_entry_ids = {e.id for e in matched_entries}
        if matched_entry_ids:
            scored = [(len(set(w.entry_ids) & matched_entry_ids), w) for w in windows]
            scored = [(score, w) for score, w in scored if score > 0]
            scored.sort(key=lambda pair: pair[0], reverse=True)
            if scored:
                return [w for _, w in scored[:max_windows]], "keyword"

    source = db.get_source(conn, source_id)
    if source is not None and source.duration:
        fraction = (beat_index - 1) / (total_beats - 1) if total_beats > 1 else 0.0
        target_time = fraction * source.duration
        nearest = sorted(windows, key=lambda w: abs((w.start + w.end) / 2 - target_time))
        return nearest[:max_windows], "chronology"

    return windows[:max_windows], "fallback_first"


@dataclass(frozen=True)
class SyncOutcome:
    beat_id: int
    source_id: str
    status: str
    candidate_count: int
    error: str | None = None
    context_method: str | None = None


def sync_beat_against_source(
    conn,
    provider: AIProvider,
    *,
    beat: "db.NarrationBeatRecord",
    source: "db.SourceRecord",
    provider_label: str,
    model_label: str,
    total_beats: int,
) -> SyncOutcome:
    """Synchronize ONE beat against ONE source. Never raises - any
    provider failure is caught, recorded as an 'error' sync_runs row, and
    returned as a SyncOutcome so the caller (sync_beats_against_sources)
    can continue with the rest of the batch untouched."""
    windows, method = _select_context_windows(
        conn, source_id=source.id, narration=beat.narration,
        beat_index=beat.beat_index, total_beats=total_beats,
    )
    subtitle_context = "\n".join(w.text for w in windows)
    transcript_excerpt = db.get_transcript_document(conn, source.id)

    ai_beat = AIBeat(beat_index=beat.beat_index, narration=beat.narration)
    source_context = SourceContext(
        source_id=source.id, source_name=source.name,
        subtitle_context=subtitle_context, transcript_excerpt=transcript_excerpt,
    )

    try:
        raw_candidates: list[SyncCandidate] = provider.synchronize_beat(ai_beat, source_context)
    except AIProviderError as e:
        db.clear_search_candidates(conn, beat_id=beat.id, source_id=source.id)
        db.add_sync_run(
            conn, beat_id=beat.id, source_id=source.id, provider=provider_label, model=model_label,
            status="error", candidate_count=0, error_message=str(e),
        )
        return SyncOutcome(beat_id=beat.id, source_id=source.id, status="error",
                            candidate_count=0, error=str(e), context_method=method)

    classified = [
        SyncCandidate(start=c.start, end=c.end, confidence=c.confidence, reason=c.reason,
                       status=classify_confidence(c.confidence))
        for c in raw_candidates
    ]
    overall_status = _overall_status([c.status for c in classified])

    db.clear_search_candidates(conn, beat_id=beat.id, source_id=source.id)
    if classified:
        db.add_search_candidates(
            conn, beat_id=beat.id, source_id=source.id, candidates=classified,
            provider=provider_label, model=model_label,
        )
    db.add_sync_run(
        conn, beat_id=beat.id, source_id=source.id, provider=provider_label, model=model_label,
        status=overall_status, candidate_count=len(classified),
    )
    return SyncOutcome(beat_id=beat.id, source_id=source.id, status=overall_status,
                        candidate_count=len(classified), context_method=method)


def determine_beats_to_sync(conn, *, mode: str, beat_id: int | None = None) -> list:
    """mode: 'all' | 'unmatched-only' | 'low-confidence-only'. beat_id,
    if given, overrides mode and returns just that one beat."""
    all_beats = db.get_narration_beats(conn)
    if beat_id is not None:
        return [b for b in all_beats if b.id == beat_id]

    if mode == "all":
        return all_beats

    summary = db.get_beat_status_summary(conn)
    if mode == "unmatched-only":
        wanted = {"unmatched", "error"}
    elif mode == "low-confidence-only":
        wanted = {"unmatched", "error", "low_confidence", "partial"}
    else:
        raise ValueError(f"unknown sync mode: {mode!r}")

    return [b for b in all_beats if summary.get(b.id, "unmatched") in wanted]


def sync_beats_against_sources(
    conn,
    provider: AIProvider,
    *,
    provider_label: str,
    model_label: str,
    mode: str = "all",
    beat_id: int | None = None,
    window_seconds: float = 12.0,
    overlap_seconds: float = 6.0,
) -> list[SyncOutcome]:
    """Top-level entry point: syncs the selected beats against every
    registered source. Ensures context windows exist for each source
    first (builds them once if missing). A failure against one source
    never stops synchronization against the others, or against other
    beats - see sync_beat_against_source's isolation guarantee."""
    sources = db.list_sources(conn)
    for source in sources:
        ensure_context_windows(conn, source_id=source.id, window_seconds=window_seconds, overlap_seconds=overlap_seconds)

    beats = determine_beats_to_sync(conn, mode=mode, beat_id=beat_id)
    total_beats = len(db.get_narration_beats(conn))

    outcomes = []
    for beat in beats:
        for source in sources:
            outcome = sync_beat_against_source(
                conn, provider, beat=beat, source=source,
                provider_label=provider_label, model_label=model_label,
                total_beats=total_beats,
            )
            outcomes.append(outcome)
    return outcomes
