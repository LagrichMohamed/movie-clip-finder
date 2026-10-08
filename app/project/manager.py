"""
Project folder structure for the multi-source design (docs/ARCHITECTURE.md).
This module fully replaces the earlier single-movie-per-project layout -
no migration/back-compat shim, per explicit instruction to make the
project match the design directly.

    projects/<name>/
        project.yaml            - project-level config (provider defaults,
                                   extraction defaults, context-window sizing)
        narration/
            narration.txt       - the English narration script
        sources/
            source_001/
                source.yaml      - this source's video/subtitles/transcript paths
            source_002/
                source.yaml
            ...
        analysis/
            project.db           - SQLite: sources, subtitle_entries,
                                    subtitle_context_windows, transcript_documents,
                                    narration_beats, search_candidates, clips, sync_runs
        clips/
            beat_001/
                source_001_candidate_001.mp4
                ...
        clips_all/                - flat copy of every clip (see ClipPaths /
                                     app/pipeline/export.py), populated once
                                     per export run, never per-clip
        manifest.json

Video/subtitle/transcript files are referenced by path, not copied into
the project - large source files may remain outside
the project ("referenced by path to avoid duplication"). Only small,
project-owned config/text files (project.yaml, source.yaml,
narration.txt) live inside the project folder itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.config.simple_yaml import dump, load, SimpleYamlError

PROJECT_SUBDIRS = ("narration", "sources", "analysis", "clips", "clips_all")

VIDEO_EXTENSIONS = (".mkv", ".mp4", ".avi", ".mov", ".m4v", ".webm")
SUBTITLE_EXTENSIONS = (".srt", ".vtt", ".ass")
TEXT_EXTENSIONS = (".txt", ".md")

_SOURCE_ID_RE = re.compile(r"^source_(\d{3,})$")

_DEFAULT_PROJECT_CONFIG = {
    "name": "",
    "provider": {"preset": "gemini", "api_key_env": "GEMINI_API_KEY"},
    "extraction": {"padding_before": 1.0, "padding_after": 1.0, "mode": "accurate"},
    "context": {"window_seconds": 12, "overlap_seconds": 6},
    "sync": {"candidates_per_beat": 3, "min_clip_seconds": 1.5},
}

_README_TEMPLATE = """\
# {name}

Project folders (docs/ARCHITECTURE.md):
- narration/  - put narration.txt here (the English voiceover script)
- sources/    - one subfolder per video source (source_001, source_002, ...),
                each with a source.yaml pointing at its video/subtitles/transcript
- analysis/   - generated: project.db (sources, beats, candidates, sync runs)
- clips/      - generated: exported clips, organized by beat then source
- clips_all/  - generated: a flat copy of every exported clip, for editing
- manifest.json - generated: full record of every exported clip

Typical flow:
    python main.py project create {name}
    python main.py source add --project {name} --video movie.mkv --subtitles movie.srt --name "My Movie"
    # (repeat source add for each additional source)
    # put narration text in narration/narration.txt (or: python main.py narration set --project {name} script.txt)
    python main.py sync --project {name}
    python main.py check-match --project {name}
    python main.py extract --project {name}
"""


class ProjectFileError(RuntimeError):
    """Raised when a file needed from a project folder can't be resolved
    unambiguously, or when a project/source config file is malformed.
    Never guessed at."""


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    narration_dir: Path
    sources_dir: Path
    analysis_dir: Path
    clips_dir: Path
    clips_all_dir: Path

    @property
    def project_yaml(self) -> Path:
        return self.root / "project.yaml"

    @property
    def narration_file(self) -> Path:
        return self.narration_dir / "narration.txt"

    @property
    def db_path(self) -> Path:
        return self.analysis_dir / "project.db"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def source_dir(self, source_id: str) -> Path:
        return self.sources_dir / source_id

    def source_yaml(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "source.yaml"


def get_project_paths(projects_root: str | Path, name: str) -> ProjectPaths:
    root = Path(projects_root) / name
    return ProjectPaths(
        root=root,
        narration_dir=root / "narration",
        sources_dir=root / "sources",
        analysis_dir=root / "analysis",
        clips_dir=root / "clips",
        clips_all_dir=root / "clips_all",
    )


def create_project(projects_root: str | Path, name: str) -> ProjectPaths:
    """Create the full folder skeleton for a new project. Idempotent -
    re-running fills in anything missing without overwriting an existing
    project.yaml."""
    paths = get_project_paths(projects_root, name)
    for d in (paths.narration_dir, paths.sources_dir, paths.analysis_dir,
              paths.clips_dir, paths.clips_all_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not paths.project_yaml.exists():
        config = dict(_DEFAULT_PROJECT_CONFIG)
        config["name"] = name
        write_project_config(paths, config)

    readme = paths.root / "README.md"
    if not readme.exists():
        readme.write_text(_README_TEMPLATE.format(name=name), encoding="utf-8")

    return paths


def read_project_config(paths: ProjectPaths) -> dict:
    if not paths.project_yaml.exists():
        raise ProjectFileError(
            f"No project.yaml at {paths.project_yaml} - run `project create` first."
        )
    try:
        return load(paths.project_yaml.read_text(encoding="utf-8"))
    except SimpleYamlError as e:
        raise ProjectFileError(f"Malformed project.yaml at {paths.project_yaml}: {e}") from e


def write_project_config(paths: ProjectPaths, config: dict) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.project_yaml.write_text(dump(config), encoding="utf-8")


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceConfig:
    source_id: str
    name: str
    video_path: str
    subtitles_path: str
    subtitles_language: str = "en"
    transcript_path: str | None = None
    transcript_language: str | None = None

    def to_yaml_dict(self) -> dict:
        d = {
            "id": self.source_id,
            "name": self.name,
            "video": self.video_path,
            "subtitles": {"file": self.subtitles_path, "language": self.subtitles_language},
        }
        if self.transcript_path:
            d["transcript"] = {"file": self.transcript_path, "language": self.transcript_language or "en"}
        return d

    @staticmethod
    def from_yaml_dict(d: dict) -> "SourceConfig":
        try:
            subtitles = d["subtitles"]
            transcript = d.get("transcript") or {}
            return SourceConfig(
                source_id=d["id"],
                name=d["name"],
                video_path=d["video"],
                subtitles_path=subtitles["file"],
                subtitles_language=subtitles.get("language", "en"),
                transcript_path=transcript.get("file"),
                transcript_language=transcript.get("language"),
            )
        except KeyError as e:
            raise ProjectFileError(f"source.yaml missing required field: {e}") from e


def _existing_source_numbers(paths: ProjectPaths) -> list[int]:
    if not paths.sources_dir.exists():
        return []
    numbers = []
    for d in paths.sources_dir.iterdir():
        if d.is_dir():
            m = _SOURCE_ID_RE.match(d.name)
            if m:
                numbers.append(int(m.group(1)))
    return numbers


def next_source_id(paths: ProjectPaths) -> str:
    existing = _existing_source_numbers(paths)
    return f"source_{(max(existing) + 1) if existing else 1:03d}"


def add_source(
    paths: ProjectPaths,
    *,
    name: str,
    video_path: str | Path,
    subtitles_path: str | Path,
    subtitles_language: str = "en",
    transcript_path: str | Path | None = None,
    transcript_language: str = "en",
) -> SourceConfig:
    """Register a new source. Video/subtitles/transcript are referenced by
    absolute path, not copied. Validates that the given paths actually
    exist before writing anything - never registers a source pointing at
    a file that isn't there."""
    video_path = Path(video_path).resolve()
    subtitles_path = Path(subtitles_path).resolve()

    if not video_path.exists():
        raise ProjectFileError(f"Video file not found: {video_path}")
    if not subtitles_path.exists():
        raise ProjectFileError(f"Subtitles file not found: {subtitles_path}")

    resolved_transcript_path = None
    if transcript_path is not None:
        resolved_transcript_path = Path(transcript_path).resolve()
        if not resolved_transcript_path.exists():
            raise ProjectFileError(f"Transcript file not found: {resolved_transcript_path}")

    source_id = next_source_id(paths)
    config = SourceConfig(
        source_id=source_id,
        name=name,
        video_path=str(video_path),
        subtitles_path=str(subtitles_path),
        subtitles_language=subtitles_language,
        transcript_path=str(resolved_transcript_path) if resolved_transcript_path else None,
        transcript_language=transcript_language if resolved_transcript_path else None,
    )

    source_dir = paths.source_dir(source_id)
    source_dir.mkdir(parents=True, exist_ok=True)
    paths.source_yaml(source_id).write_text(dump(config.to_yaml_dict()), encoding="utf-8")

    return config


def read_source(paths: ProjectPaths, source_id: str) -> SourceConfig:
    yaml_path = paths.source_yaml(source_id)
    if not yaml_path.exists():
        raise ProjectFileError(f"No such source: {source_id} (looked for {yaml_path})")
    try:
        return SourceConfig.from_yaml_dict(load(yaml_path.read_text(encoding="utf-8")))
    except SimpleYamlError as e:
        raise ProjectFileError(f"Malformed source.yaml at {yaml_path}: {e}") from e


def list_sources(paths: ProjectPaths) -> list[SourceConfig]:
    """Sources in ascending source_id order. Empty list if none registered
    yet (not an error - a freshly created project has no sources)."""
    numbers = sorted(_existing_source_numbers(paths))
    return [read_source(paths, f"source_{n:03d}") for n in numbers]


# ---------------------------------------------------------------------------
# Narration
# ---------------------------------------------------------------------------

def set_narration(paths: ProjectPaths, narration_text: str) -> Path:
    paths.narration_dir.mkdir(parents=True, exist_ok=True)
    paths.narration_file.write_text(narration_text, encoding="utf-8")
    return paths.narration_file


def read_narration(paths: ProjectPaths) -> str:
    if not paths.narration_file.exists():
        raise ProjectFileError(
            f"No narration set for this project (expected {paths.narration_file}). "
            f"Run `narration set` first."
        )
    return paths.narration_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Generic single-file discovery (used by e.g. `narration set` with no path arg)
# ---------------------------------------------------------------------------

def find_single_file(directory: Path, extensions: tuple[str, ...], kind_label: str) -> Path:
    """Find exactly one file with a matching extension in `directory`.
    Raises ProjectFileError on zero or multiple matches - never guesses."""
    if not directory.exists():
        raise ProjectFileError(f"{kind_label} folder does not exist: {directory}")
    candidates = sorted(
        f for f in directory.iterdir() if f.is_file() and f.suffix.lower() in extensions
    )
    if not candidates:
        raise ProjectFileError(
            f"No {kind_label} file found in {directory} (looked for {', '.join(extensions)})"
        )
    if len(candidates) > 1:
        names = ", ".join(f.name for f in candidates)
        raise ProjectFileError(
            f"Multiple {kind_label} files found in {directory}: {names} - "
            f"pass the path explicitly to pick one."
        )
    return candidates[0]
