"""
Overlap resolution for synchronized candidates (per source).

Problem: two beats can both point at the same moment of the same video,
which in the final edit means the same footage appears twice. Rule:
footage appears ONCE. When two candidates overlap, one of them keeps the
footage and the other beat switches to a different candidate.

Who keeps the footage: the beat with the more confident match. A weak
guess should never displace a strong match just because its beat comes
earlier in the script. On a tie, the earlier beat keeps it and the later
beat switches.

If a beat has no non-overlapping candidate at all, it still gets a clip
(every beat must have one):
  1. its best candidate is trimmed to the longest part that doesn't repeat
     already-used footage, if that part is at least `min_clip_seconds`;
  2. otherwise its best candidate is kept as-is, with the reason noting
     the overlap so it's visible in `inspect`.

Only candidates from the SAME source can overlap - different sources are
different timelines. Callers run this once per source.

Pure functions, no I/O, no AI calls.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

from app.ai.provider import SyncCandidate

DEFAULT_TOLERANCE = 0.05  # seconds of overlap ignored (subtitle timing jitter)


def _overlaps(start: float, end: float, claimed: Iterable[tuple[float, float]], tolerance: float) -> bool:
    for claimed_start, claimed_end in claimed:
        if min(end, claimed_end) - max(start, claimed_start) > tolerance:
            return True
    return False


def _subtract(start: float, end: float, claimed: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of [start, end] not covered by any claimed range."""
    pieces = [(start, end)]
    for claimed_start, claimed_end in claimed:
        remaining = []
        for piece_start, piece_end in pieces:
            if claimed_end <= piece_start or claimed_start >= piece_end:
                remaining.append((piece_start, piece_end))
                continue
            if claimed_start > piece_start:
                remaining.append((piece_start, claimed_start))
            if claimed_end < piece_end:
                remaining.append((claimed_end, piece_end))
        pieces = remaining
    return [p for p in pieces if p[1] - p[0] > 0]


def resolve_overlaps(
    per_beat: dict[int, list[SyncCandidate]],
    *,
    max_per_beat: int,
    min_clip_seconds: float = 1.5,
    pre_claimed: Iterable[tuple[float, float]] = (),
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[int, list[SyncCandidate]]:
    """per_beat: beat_index -> candidates for ONE source. pre_claimed:
    ranges already held by beats NOT in this call (e.g. a partial re-sync
    must not collide with clips other beats already have). Returns
    beat_index -> at most max_per_beat non-overlapping candidates, best
    confidence first. Every beat that had at least one candidate keeps at
    least one."""
    if max_per_beat < 1:
        raise ValueError("max_per_beat must be >= 1")

    claimed: list[tuple[float, float]] = list(pre_claimed)
    ordered = {idx: sorted(cands, key=lambda c: -c.confidence) for idx, cands in per_beat.items()}
    selected: dict[int, list[SyncCandidate]] = {idx: [] for idx in per_beat}

    # Most confident beat picks first; ties go to the earlier beat.
    priority = sorted((idx for idx, cands in ordered.items() if cands),
                      key=lambda idx: (-ordered[idx][0].confidence, idx))

    # Phase 1: every beat's primary - first candidate that doesn't overlap.
    needs_fallback: list[int] = []
    for idx in priority:
        for cand in ordered[idx]:
            if not _overlaps(cand.start, cand.end, claimed, tolerance):
                selected[idx].append(cand)
                claimed.append((cand.start, cand.end))
                break
        else:
            needs_fallback.append(idx)

    # Phase 1b: beats with no clean candidate still get one.
    for idx in needs_fallback:
        chosen = None
        for cand in ordered[idx]:
            pieces = _subtract(cand.start, cand.end, claimed)
            if pieces:
                start, end = max(pieces, key=lambda p: p[1] - p[0])
                if end - start >= min_clip_seconds:
                    chosen = replace(
                        cand, start=start, end=end,
                        reason=f"{cand.reason} (trimmed so it doesn't repeat footage already used by another beat)",
                    )
                    break
        if chosen is None:
            best = ordered[idx][0]
            chosen = replace(
                best,
                reason=f"{best.reason} (overlaps footage used by another beat - no non-overlapping alternative was available)",
            )
        selected[idx].append(chosen)
        claimed.append((chosen.start, chosen.end))

    # Phase 2: alternates, round-robin so no beat hogs the free footage.
    for _ in range(max_per_beat - 1):
        for idx in priority:
            if len(selected[idx]) >= max_per_beat:
                continue
            for cand in ordered[idx]:
                if not _overlaps(cand.start, cand.end, claimed, tolerance):
                    selected[idx].append(cand)
                    claimed.append((cand.start, cand.end))
                    break

    return {idx: sorted(cands, key=lambda c: -c.confidence) for idx, cands in selected.items()}
