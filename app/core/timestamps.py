"""
Timestamp and padding utilities.

Per AGENTS.md rules:
- All timestamps are stored/handled internally as floating-point seconds.
- Padding must never push a range outside [0, movie_duration].
- Never silently discard the original (unpadded) range — callers should
  keep both.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimeRange:
    """A range in seconds. `start` and `end` are inclusive/exclusive by convention
    (start <= t < end), always in seconds, always start <= end."""
    start: float
    end: float

    def __post_init__(self):
        if self.start < 0:
            raise ValueError(f"start must be >= 0, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")

    @property
    def duration(self) -> float:
        return self.end - self.start


def srt_timestamp_to_seconds(ts: str) -> float:
    """Convert a subtitle timestamp to seconds. Accepts SRT's
    'HH:MM:SS,mmm', SRT/VTT's 'HH:MM:SS.mmm', and VTT's shorter
    'MM:SS.mmm' form (hours are optional in WebVTT)."""
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        hh, mm, rest = parts
    elif len(parts) == 2:
        hh = "0"
        mm, rest = parts
    else:
        raise ValueError(f"Unrecognized timestamp format: {ts!r}")
    ss, _, ms = rest.partition(".")
    total = int(hh) * 3600 + int(mm) * 60 + int(ss)
    if ms:
        total += int(ms.ljust(3, "0")[:3]) / 1000.0
    return float(total)


def seconds_to_srt_timestamp(seconds: float) -> str:
    """Convert seconds back to an SRT-style 'HH:MM:SS,mmm' string. Presentation only."""
    if seconds < 0:
        raise ValueError("seconds must be >= 0")
    ms_total = round(seconds * 1000)
    hh, rem = divmod(ms_total, 3600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def apply_padding(
    relevant: TimeRange,
    padding_before: float,
    padding_after: float,
    movie_duration: float | None = None,
) -> TimeRange:
    """
    Expand a relevant range by padding_before/padding_after seconds,
    clamped to [0, movie_duration] if movie_duration is given.

    This never mutates `relevant` — it returns a new TimeRange. The caller
    is responsible for keeping the original `relevant` range around
    (e.g. in a manifest) alongside the padded export range.
    """
    if padding_before < 0 or padding_after < 0:
        raise ValueError("padding must be >= 0")

    start = relevant.start - padding_before
    end = relevant.end + padding_after

    start = max(0.0, start)
    if movie_duration is not None:
        if movie_duration < 0:
            raise ValueError("movie_duration must be >= 0")
        end = min(movie_duration, end)
        start = min(start, movie_duration)

    return TimeRange(start=start, end=max(start, end))
