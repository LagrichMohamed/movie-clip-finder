"""
Synchronization engine (docs/ARCHITECTURE.md): orchestrates the
narration-beat -> per-source AI-driven timestamp matching pipeline.

REQUEST-COUNT OPTIMIZATION (product decision, not in the original design
doc): free-tier API quotas are request-count-limited (e.g. 25/day), not
primarily token-limited, and this project's requests were originally one
per (beat, source) pair - a project with 10 beats and 2 sources made 20+
requests for one sync. This engine now makes ONE request PER SOURCE,
covering every beat being synced in that run at once
(AIProvider.synchronize_beats_batch) - so the same project makes 2
requests total (plus 1 for beat generation on first run). The full
subtitle track for the source is sent as context (not a prefiltered
subset) since batching removes the per-beat context budget that made
local prefiltering/windowing useful - a feature-length movie's subtitle
track comfortably fits one modern context window.

Per AGENTS.md's isolation guarantee: a provider failure for one source
must never crash synchronization against other sources - it's recorded
(status='error' for every beat in that source's batch) and the run
continues.

Per explicit product decision: the model is now instructed (see the
system prompt in app/ai/openai_compatible.py) to always provide at least
one best-effort candidate per beat rather than returning nothing when
unsure - "unmatched" should now be rare (empty/unusable source context),
not the default outcome for an imperfect match.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.ai.provider import AIProvider, AIProviderError, Beat as AIBeat, SourceContext, SyncCandidate
from app.database import db
from app.sync.context import build_context_windows  # kept for optional future use; not on the batched path
from app.sync.overlap import resolve_overlaps

DEFAULT_CANDIDATES_PER_BEAT = 3
DEFAULT_MIN_CLIP_SECONDS = 1.5
# Ask the model for a few more than the project wants, so overlap
# resolution has alternates to fall back on; the final list is cut to the
# project's candidates_per_beat.
EXTRA_REQUESTED_CANDIDATES = 2
MAX_REQUESTED_CANDIDATES = 10

MATCHED_THRESHOLD = 0.75
PARTIAL_THRESHOLD = 0.4

_STATUS_RANK = {"matched": 0, "partial": 1, "low_confidence": 2, "unmatched": 3, "error": 4}


def classify_confidence(confidence: float) -> str:
    """Maps a single candidate's confidence to a status. 'unmatched' is
    NOT produced here - it only applies to a (beat, source) pair with
    zero candidates at all, decided by the caller."""
    if confidence >= MATCHED_THRESHOLD:
        return "matched"
    if confidence >= PARTIAL_THRESHOLD:
        return "partial"
    return "low_confidence"


def _overall_status(statuses: list[str]) -> str:
    if not statuses:
        return "unmatched"
    return min(statuses, key=lambda s: _STATUS_RANK.get(s, 99))


def build_full_subtitle_context(entries: list) -> str:
    """Every subtitle entry for a source, timestamped, in chronological
    order - the context sent for a batched synchronize_beats_batch call.
    Unlike the old per-beat windowing, this is NOT filtered/narrowed:
    batching all beats into one request means there's no per-beat context
    budget to protect, so the model gets full information."""
    ordered = sorted(entries, key=lambda e: e.start)
    return "\n".join(f"[{e.start:.1f}s] {e.text}" for e in ordered)


def ensure_context_windows(
    conn, *, source_id: str, window_seconds: float, overlap_seconds: float, force_rebuild: bool = False,
) -> int:
    """Builds and stores context windows for a source if it doesn't have
    any yet. Not used by the current batched sync path (see module
    docstring) - retained for any future feature that wants bounded
    per-beat context again (e.g. a provider with a much smaller context
    window, or explicit cost/latency tuning)."""
    if not force_rebuild and db.get_context_windows(conn, source_id):
        return 0
    entries = db.get_subtitle_entries(conn, source_id)
    windows = build_context_windows(entries, window_seconds=window_seconds, overlap_seconds=overlap_seconds)
    return db.add_context_windows(conn, source_id=source_id, windows=windows)


@dataclass(frozen=True)
class SyncOutcome:
    beat_id: int
    source_id: str
    status: str
    candidate_count: int
    error: str | None = None


def sync_beats_against_one_source(
    conn,
    provider: AIProvider,
    *,
    beats: list,  # list[db.NarrationBeatRecord]
    source,       # db.SourceRecord
    provider_label: str,
    model_label: str,
    candidates_per_beat: int = DEFAULT_CANDIDATES_PER_BEAT,
    min_clip_seconds: float = DEFAULT_MIN_CLIP_SECONDS,
) -> list[SyncOutcome]:
    """Synchronize ALL given beats against ONE source in a SINGLE AI
    request. Never raises - a provider failure is caught once and applied
    to every beat in this batch as a recorded 'error' sync_runs row, and
    returned as a list of SyncOutcome so the caller
    (sync_beats_against_sources) can continue with other sources
    untouched."""
    if not beats:
        return []

    entries = db.get_subtitle_entries(conn, source.id)
    subtitle_context = build_full_subtitle_context(entries)
    transcript_excerpt = db.get_transcript_document(conn, source.id)

    ai_beats = [AIBeat(beat_index=b.beat_index, narration=b.narration) for b in beats]
    source_context = SourceContext(
        source_id=source.id, source_name=source.name,
        subtitle_context=subtitle_context, transcript_excerpt=transcript_excerpt,
    )

    requested = min(candidates_per_beat + EXTRA_REQUESTED_CANDIDATES, MAX_REQUESTED_CANDIDATES)
    try:
        batch_results: dict[int, list[SyncCandidate]] = provider.synchronize_beats_batch(
            ai_beats, source_context, max_candidates_per_beat=requested,
        )
    except AIProviderError as e:
        outcomes = []
        for beat in beats:
            db.clear_search_candidates(conn, beat_id=beat.id, source_id=source.id)
            db.add_sync_run(
                conn, beat_id=beat.id, source_id=source.id, provider=provider_label, model=model_label,
                status="error", candidate_count=0, error_message=str(e),
            )
            outcomes.append(SyncOutcome(beat_id=beat.id, source_id=source.id, status="error",
                                         candidate_count=0, error=str(e)))
        return outcomes

    # Enforce "footage appears once" ourselves - the prompt asks the model
    # to avoid overlaps, but this never relies on it. Beats NOT in this run
    # keep their existing clips, so their ranges count as already claimed.
    in_run_ids = {b.id for b in beats}
    pre_claimed = [
        (c.start, c.end) for c in db.get_all_search_candidates(conn)
        if c.source_id == source.id and c.beat_id not in in_run_ids
    ]
    resolved = resolve_overlaps(
        {b.beat_index: list(batch_results.get(b.beat_index, [])) for b in beats},
        max_per_beat=candidates_per_beat, min_clip_seconds=min_clip_seconds, pre_claimed=pre_claimed,
    )

    outcomes = []
    for beat in beats:
        raw_candidates = resolved.get(beat.beat_index, [])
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
        outcomes.append(SyncOutcome(beat_id=beat.id, source_id=source.id, status=overall_status,
                                     candidate_count=len(classified)))
    return outcomes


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
    candidates_per_beat: int = DEFAULT_CANDIDATES_PER_BEAT,
    min_clip_seconds: float = DEFAULT_MIN_CLIP_SECONDS,
) -> list[SyncOutcome]:
    """Top-level entry point: syncs the selected beats against every
    registered source, making exactly ONE AI request per source
    (regardless of how many beats are being synced) - see module
    docstring. window_seconds/overlap_seconds are accepted for CLI/config
    compatibility but are currently unused by this batched path (kept for
    a possible future bounded-context mode)."""
    sources = db.list_sources(conn)
    beats = determine_beats_to_sync(conn, mode=mode, beat_id=beat_id)
    if not beats or not sources:
        return []

    outcomes = []
    for source in sources:
        outcomes.extend(sync_beats_against_one_source(
            conn, provider, beats=beats, source=source,
            provider_label=provider_label, model_label=model_label,
            candidates_per_beat=candidates_per_beat, min_clip_seconds=min_clip_seconds,
        ))
    return outcomes
