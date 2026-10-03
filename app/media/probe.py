"""
Movie metadata extraction via ffprobe (ships alongside FFmpeg).

Filename, duration, resolution, fps,
codec, audio streams are gathered up front so a movie only needs indexing
once. This module only reads metadata — it never modifies the source file.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class FFprobeNotFoundError(RuntimeError):
    pass


class ProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class MovieMetadata:
    file_path: str
    title: str          # defaults to filename stem; user can override later
    duration: float | None
    fps: float | None
    width: int | None
    height: int | None
    codec: str | None
    audio_codec: str | None
    file_size: int | None


def _ffprobe_bin() -> str:
    binary = shutil.which("ffprobe")
    if not binary:
        raise FFprobeNotFoundError(
            "ffprobe was not found on PATH (it ships with FFmpeg). "
            "Install FFmpeg and ensure its bin/ folder is on PATH."
        )
    return binary


def _parse_fps(rate_str: str | None) -> float | None:
    """ffprobe reports frame rate as 'num/den' (e.g. '24000/1001')."""
    if not rate_str or rate_str == "0/0":
        return None
    if "/" in rate_str:
        num, _, den = rate_str.partition("/")
        try:
            num_f, den_f = float(num), float(den)
            return num_f / den_f if den_f else None
        except ValueError:
            return None
    try:
        return float(rate_str)
    except ValueError:
        return None


def probe_movie(path: str | Path) -> MovieMetadata:
    """Run ffprobe against `path` and return structured metadata.
    Raises ProbeError if the file can't be read/isn't a valid media file."""
    path = Path(path)
    if not path.exists():
        raise ProbeError(f"File not found: {path}")

    ffprobe_bin = _ffprobe_bin()
    cmd = [
        ffprobe_bin, "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise ProbeError(f"ffprobe returned unparseable output for {path}: {e}")

    fmt = data.get("format", {})
    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = None
    if fmt.get("duration") is not None:
        try:
            duration = float(fmt["duration"])
        except ValueError:
            duration = None

    return MovieMetadata(
        file_path=str(path),
        title=path.stem,
        duration=duration,
        fps=_parse_fps(video_stream.get("r_frame_rate")) if video_stream else None,
        width=video_stream.get("width") if video_stream else None,
        height=video_stream.get("height") if video_stream else None,
        codec=video_stream.get("codec_name") if video_stream else None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        file_size=path.stat().st_size,
    )
