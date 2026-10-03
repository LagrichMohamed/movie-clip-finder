"""
Subtitle context windows (docs/ARCHITECTURE.md's "Subtitle context windows"
section): overlapping windows of subtitle text, built from
subtitle_entries and sized by window_seconds/overlap_seconds. This is the
unit of subtitle context actually sent to the AI for synchronize_beat -
not the whole movie's subtitle track, and not single isolated lines
either.

Overlap exists so a line of dialogue near a window boundary still gets
full context on both sides, rather than being awkwardly split between two
non-overlapping windows.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextWindow:
    window_index: int
    start: float
    end: float
    text: str            # subtitle lines in this window, each prefixed with its own timestamp, for the AI prompt
    entry_ids: list[int]


def build_context_windows(
    entries: list, *, window_seconds: float = 12.0, overlap_seconds: float = 6.0,
) -> list[ContextWindow]:
    """Slide a window_seconds-wide window across the subtitle timeline in
    steps of (window_seconds - overlap_seconds), collecting every entry
    that overlaps each window. Empty windows (no dialogue in that span -
    common for long stretches of a movie) are skipped, not emitted.

    entries: objects with .id/.start/.end/.text (typically
    app.database.db.IndexedSubtitleEntry, fetched AFTER the entries have
    been stored - windows reference real subtitle_entries.id values).
    """
    if not entries:
        return []
    if window_seconds <= 0:
        raise ValueError("window_seconds must be > 0")
    if overlap_seconds < 0 or overlap_seconds >= window_seconds:
        raise ValueError("overlap_seconds must be >= 0 and < window_seconds")

    step = window_seconds - overlap_seconds
    last_entry_end = max(e.end for e in entries)

    windows: list[ContextWindow] = []
    window_index = 0
    window_start = 0.0

    while window_start < last_entry_end:
        window_end = window_start + window_seconds
        window_entries = [e for e in entries if e.start < window_end and e.end > window_start]
        if window_entries:
            window_index += 1
            lines = "\n".join(f"[{e.start:.1f}s] {e.text}" for e in window_entries)
            windows.append(ContextWindow(
                window_index=window_index, start=window_start, end=window_end,
                text=lines, entry_ids=[e.id for e in window_entries],
            ))
        window_start += step

    return windows
