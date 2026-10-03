"""
Minimal, dependency-free subtitle parser for SRT and WebVTT.

Only responsible for turning subtitle file content into a list of
SubtitleEntry objects with second-precision start/end times. Does NOT
attempt offset correction (see app/subtitles/sync.py) or semantic
matching - those are separate layers.

Format detection is automatic (by file extension when reading from disk,
or by content when given raw text): both formats share the same cue
structure (an optional identifier, a "start --> end" line, then text),
differing mainly in timestamp punctuation (comma vs. period) and VTT's
optional file header / NOTE blocks / cue settings / hour-omitting
timestamps. One parser handles both rather than duplicating the cue-block
logic per format.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.timestamps import srt_timestamp_to_seconds

# Matches HH:MM:SS[.,]mmm --> HH:MM:SS[.,]mmm, or VTT's shorter MM:SS.mmm
# form on either side. Cue settings after the second timestamp (e.g.
# "align:start position:10%") are ignored - search() only needs the two
# timestamp groups, whatever trails them on the line is irrelevant here.
_TIME_LINE_RE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}|\d{1,2}:\d{2}[,.]\d{1,3})"
    r"\s*-->\s*"
    r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}|\d{1,2}:\d{2}[,.]\d{1,3})"
)


@dataclass(frozen=True)
class SubtitleEntry:
    sequence: int
    start: float  # seconds
    end: float  # seconds
    text: str


def parse_subtitle(content: str) -> list[SubtitleEntry]:
    """Parse raw SRT or WebVTT content into a list of SubtitleEntry,
    ordered as given.

    Tolerant of:
    - CRLF or LF line endings
    - Blank-line-separated blocks
    - Missing/duplicate/non-numeric cue identifiers (VTT allows text
      identifiers; falls back to a positional index)
    - Multi-line subtitle text
    - A leading "WEBVTT" header line/block, with or without metadata after it
    - "NOTE ..." comment blocks (VTT) - skipped entirely, never treated as
      subtitle text
    - VTT cue settings trailing the timestamp line (e.g. "align:start")
    - VTT's hour-omitting MM:SS.mmm timestamps
    """
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", content.strip())

    entries: list[SubtitleEntry] = []
    for i, block in enumerate(blocks, start=1):
        lines = [l for l in block.split("\n") if l.strip() != ""]
        if not lines:
            continue

        first_line = lines[0].strip()
        if first_line.upper().startswith("WEBVTT"):
            continue  # header block - never subtitle content
        if first_line.upper().startswith("NOTE"):
            continue  # comment block - never subtitle content

        time_line_idx = None
        for idx, line in enumerate(lines):
            if _TIME_LINE_RE.search(line):
                time_line_idx = idx
                break
        if time_line_idx is None:
            continue  # malformed block, skip rather than guess

        match = _TIME_LINE_RE.search(lines[time_line_idx])
        start = srt_timestamp_to_seconds(match.group(1))
        end = srt_timestamp_to_seconds(match.group(2))

        # cue identifier (if any) is the line(s) before the time line -
        # SRT uses a numeric sequence; VTT identifiers may be arbitrary
        # text, so only use it as the sequence number when it's numeric,
        # otherwise fall back to the block's position.
        seq = i
        if time_line_idx > 0 and lines[0].strip().isdigit():
            seq = int(lines[0].strip())

        text_lines = lines[time_line_idx + 1:]
        text = "\n".join(text_lines).strip()

        entries.append(SubtitleEntry(sequence=seq, start=start, end=end, text=text))

    return entries


def parse_subtitle_file(path: str) -> list[SubtitleEntry]:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return parse_subtitle(f.read())


# Backward-compatible aliases: the parsing logic now handles both SRT and
# VTT, but the original SRT-specific names are kept working since "SRT" is
# still the overwhelmingly common case and existing callers use these names.
parse_srt = parse_subtitle
parse_srt_file = parse_subtitle_file


def search_entries(entries: list[SubtitleEntry], keywords: list[str]) -> list[SubtitleEntry]:
    """Very small keyword filter — case-insensitive substring match on any keyword.
    Used as a local prefilter to narrow what gets sent to the AI for
    synchronization (see app/sync/engine.py) - deliberately dumb, not a
    replacement for the AI's own semantic judgment.
    """
    if not keywords:
        return []
    lowered = [k.lower() for k in keywords if k.strip()]
    return [e for e in entries if any(k in e.text.lower() for k in lowered)]
