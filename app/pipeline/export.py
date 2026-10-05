"""
Clip extraction + manifest generation for the multi-source design
(docs/ARCHITECTURE.md). Connects persisted search_candidates to actual
FFmpeg extraction, organized as:

    clips/beat_{beat_id:03d}/source_{source_id}_candidate_{n:03d}.mp4

plus a flat `clips_all/` copy of everything (populated once per run, not
per-clip - see flatten_clips_into_collection_folder), and a manifest.json
matching the doc's exact schema:

    {
      "clip_id": "beat_003_source_001_candidate_01",
      "beat_id": 3,
      "narration": "...",
      "source": {
        "source_id": "source_001", "video": "...",
        "relevant_start": ..., "relevant_end": ...,
        "export_start": ..., "export_end": ...
      },
      "retrieval": {"confidence": 0.92},
      "clip_file": "clips/beat_003/source_001_candidate_01.mp4"
    }

Per AGENTS.md: a failure extracting one candidate must never abort the
whole export run.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from app.core.timestamps import TimeRange, apply_padding
from app.extraction.ffmpeg_extractor import extract_clip, ExtractionError, FFmpegNotFoundError


@dataclass(frozen=True)
class ExportWarning:
    clip_id: str
    message: str


@dataclass(frozen=True)
class ExportError:
    clip_id: str
    message: str


@dataclass(frozen=True)
class ManifestEntry:
    clip_id: str
    beat_id: int
    narration: str
    source_id: str
    video_path: str
    relevant_start: float
    relevant_end: float
    export_start: float
    export_end: float
    confidence: float | None
    clip_file: str

    def to_dict(self) -> dict:
        return {
            "clip_id": self.clip_id,
            "beat_id": self.beat_id,
            "narration": self.narration,
            "source": {
                "source_id": self.source_id,
                "video": self.video_path,
                "relevant_start": self.relevant_start,
                "relevant_end": self.relevant_end,
                "export_start": self.export_start,
                "export_end": self.export_end,
            },
            "retrieval": {"confidence": self.confidence},
            "clip_file": self.clip_file,
        }


@dataclass
class ExportResult:
    entries: list[ManifestEntry] = field(default_factory=list)
    output_paths: list[Path] = field(default_factory=list)
    warnings: list[ExportWarning] = field(default_factory=list)
    errors: list[ExportError] = field(default_factory=list)

    def to_manifest_dict(self) -> dict:
        return {"clips": [e.to_dict() for e in self.entries]}

    def write_manifest(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_manifest_dict(), indent=2), encoding="utf-8")
        return path


@dataclass(frozen=True)
class CandidateToExport:
    """What export_candidates_to_clips needs for one candidate - callers
    (main.py) build this list from db.get_search_candidates_for_beat +
    db.get_narration_beats + db.get_source, so this module stays decoupled
    from the database layer."""
    beat_id: int
    narration: str
    source_id: str
    video_path: str
    source_duration: float | None
    candidate_index: int
    relevant_start: float
    relevant_end: float
    confidence: float | None


def export_candidates_to_clips(
    candidates: list[CandidateToExport],
    *,
    clips_dir: str | Path,
    padding_before: float = 1.0,
    padding_after: float = 1.0,
    mode: str = "accurate",
    max_candidate_duration: float = 30.0,
    allow_audio_reencode: bool = False,
) -> ExportResult:
    """Export every given candidate to
    clips_dir/beat_{beat_id:03d}/{source_id}_candidate_{n:03d}.mp4,
    padded and clamped to [0, source_duration] when known. Never raises
    for a single bad candidate - errors are collected per clip_id and the
    rest of the batch still runs."""
    clips_dir = Path(clips_dir)
    result = ExportResult()

    for c in candidates:
        clip_id = f"beat_{c.beat_id:03d}_{c.source_id}_candidate_{c.candidate_index:02d}"
        relevant_range = TimeRange(start=c.relevant_start, end=c.relevant_end)
        export_range = apply_padding(relevant_range, padding_before, padding_after, movie_duration=c.source_duration)

        if export_range.duration > max_candidate_duration:
            result.warnings.append(ExportWarning(
                clip_id=clip_id,
                message=(f"Candidate exceeds recommended duration "
                         f"({export_range.duration:.1f}s > {max_candidate_duration:.1f}s) - exported anyway."),
            ))

        beat_dir = clips_dir / f"beat_{c.beat_id:03d}"
        output_filename = f"{c.source_id}_candidate_{c.candidate_index:02d}.mp4"
        output_path = beat_dir / output_filename

        try:
            extraction = extract_clip(
                c.video_path, output_path, export_range, mode=mode,
                allow_audio_reencode=allow_audio_reencode,
            )
        except (ExtractionError, FFmpegNotFoundError) as e:
            result.errors.append(ExportError(clip_id=clip_id, message=str(e)))
            continue

        result.output_paths.append(extraction.output_path)
        result.entries.append(ManifestEntry(
            clip_id=clip_id, beat_id=c.beat_id, narration=c.narration,
            source_id=c.source_id, video_path=c.video_path,
            relevant_start=relevant_range.start, relevant_end=relevant_range.end,
            export_start=export_range.start, export_end=export_range.end,
            confidence=c.confidence,
            clip_file=(Path("clips") / f"beat_{c.beat_id:03d}" / output_filename).as_posix(),
        ))

    return result


def flatten_clips_into_collection_folder(clips_dir: str | Path, clips_all_dir: str | Path) -> int:
    """Copy every .mp4 under clips_dir/beat_*/... into a single flat
    clips_all_dir, with beat/source/candidate encoded in the filename so
    nothing collides. Runs once, after a whole export batch completes -
    never per-clip. This is a COPY: clips/beat_NNN/... is never altered,
    and re-running only adds/overwrites files that changed (mtime-based
    skip would add complexity for little benefit at this scale - a
    straight copy is simple and correct; the source of truth is always
    clips/beat_NNN/).
    """
    clips_dir = Path(clips_dir)
    clips_all_dir = Path(clips_all_dir)
    clips_all_dir.mkdir(parents=True, exist_ok=True)

    if not clips_dir.exists():
        return 0

    copied = 0
    for beat_dir in sorted(clips_dir.iterdir()):
        if not beat_dir.is_dir():
            continue
        for clip_file in sorted(beat_dir.glob("*.mp4")):
            flat_name = f"{beat_dir.name}_{clip_file.name}"
            shutil.copyfile(clip_file, clips_all_dir / flat_name)
            copied += 1

    return copied
