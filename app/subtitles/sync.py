"""
Subtitle/release synchronization. A subtitle can be correct for the movie but wrong for the specific
release - different FPS, different cut, a constant time shift.

Important limitation, stated plainly rather than glossed over: without
an audio transcript to compare against (that's the WhisperX fallback,
not built yet), this module CANNOT automatically discover
whether a subtitle is in sync. What it CAN do:

  1. A duration sanity check - catches "wrong release entirely" (wrong
     cut, wrong episode, truncated file), not fine-grained drift.
  2. FPS-mismatch detection - flags when subtitle_fps != video_fps,
     which usually means linear scaling is needed, not a constant offset.
  3. Anchor-based offset calculation - the user supplies one or more
     (subtitle_timestamp, actual_timestamp) pairs they've confirmed by
     eye/ear, and this computes the constant-offset correction (and
     warns if the anchors disagree, which signals drift a constant
     offset can't fix).

Per AGENTS.md: never silently alter timestamps. The computed offset is
returned for the caller to inspect and explicitly apply - it is never
written to the database automatically.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SyncAnchor:
    subtitle_timestamp: float
    actual_timestamp: float

    @property
    def offset(self) -> float:
        """Positive means the subtitle runs early and needs to be shifted later."""
        return self.actual_timestamp - self.subtitle_timestamp


@dataclass(frozen=True)
class SyncResult:
    offset: float
    confidence: float   # 0.0-1.0, a rough signal, not a statistical guarantee
    method: str
    notes: str = ""


def duration_sanity_check(
    video_duration: float, subtitle_last_end: float, tolerance: float = 5.0
) -> SyncResult:
    """Compare overall video duration against the last subtitle timestamp.
    This is a coarse check for a grossly wrong release (wrong cut, wrong
    episode, truncated file) - it does NOT confirm fine-grained sync, and
    passing it is not evidence the subtitle is actually aligned."""
    if video_duration < 0 or subtitle_last_end < 0:
        raise ValueError("durations must be >= 0")

    diff = abs(video_duration - subtitle_last_end)
    if diff <= tolerance:
        return SyncResult(
            offset=0.0,
            confidence=0.5,
            method="duration_check",
            notes=(
                f"Video duration and last subtitle timestamp differ by {diff:.1f}s "
                f"(within {tolerance:.1f}s tolerance). This does NOT confirm the "
                f"subtitle is in sync, only that it isn't a wildly wrong release."
            ),
        )
    return SyncResult(
        offset=0.0,
        confidence=0.0,
        method="duration_check",
        notes=(
            f"WARNING: video duration ({video_duration:.1f}s) and last subtitle "
            f"timestamp ({subtitle_last_end:.1f}s) differ by {diff:.1f}s - possible "
            f"wrong release, wrong cut, or truncated file. Investigate before "
            f"trusting this subtitle at all."
        ),
    )


def detect_fps_mismatch(
    video_fps: float | None, subtitle_fps: float | None, tolerance: float = 0.01
) -> tuple[float, str] | None:
    """Returns (scale_factor, note) if video_fps and subtitle_fps meaningfully
    differ, else None. A scale factor != 1.0 means every subtitle timestamp
    would need multiplying by it - a constant offset alone will NOT fix this
    (it drifts more the further into the movie you go)."""
    if not video_fps or not subtitle_fps or subtitle_fps <= 0:
        return None

    ratio = video_fps / subtitle_fps
    if abs(ratio - 1.0) <= tolerance:
        return None

    return (
        ratio,
        f"Subtitle FPS ({subtitle_fps}) != video FPS ({video_fps}). Applying a "
        f"scale factor of {ratio:.5f} to every timestamp may be needed - a "
        f"constant offset will not correct this properly since the error grows "
        f"across the film's runtime.",
    )


def offset_from_anchors(anchors: list[SyncAnchor]) -> SyncResult:
    """Compute a constant-offset correction from one or more confirmed anchor
    points. Disagreement between anchors signals drift (usually an FPS
    mismatch) that a constant offset can't fix - confidence drops sharply
    and the notes say so rather than returning a falsely confident number."""
    if not anchors:
        raise ValueError("at least one anchor is required")

    offsets = [a.offset for a in anchors]
    mean_offset = sum(offsets) / len(offsets)

    if len(anchors) == 1:
        return SyncResult(
            offset=mean_offset,
            confidence=0.6,
            method="single_anchor",
            notes=(
                "Only one anchor provided - this catches a constant time shift "
                "but cannot detect frame-rate drift across the film. Provide a "
                "second anchor near the end of the movie to check for drift."
            ),
        )

    spread = max(offsets) - min(offsets)
    if spread > 1.0:
        return SyncResult(
            offset=mean_offset,
            confidence=0.3,
            method="multi_anchor",
            notes=(
                f"Anchors disagree by {spread:.2f}s - this looks like frame-rate "
                f"drift, not a constant offset. A single offset correction will "
                f"not fix this properly; consider a release matching the video's "
                f"actual FPS instead (see detect_fps_mismatch)."
            ),
        )

    return SyncResult(
        offset=mean_offset,
        confidence=0.9,
        method="multi_anchor",
        notes=f"{len(anchors)} anchors agree within {spread:.2f}s - consistent with a constant offset.",
    )
