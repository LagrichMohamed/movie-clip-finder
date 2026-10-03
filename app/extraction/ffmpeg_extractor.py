"""
FFmpeg-based clip extraction.

Per AGENTS.md:
- Do not crop, resize, add subtitles/music/effects during extraction.
- Support "fast" (stream copy) and "accurate" (re-encode) modes.
- Never invent timestamps or silently swallow FFmpeg failures.

Audio preservation: normal extraction must
NEVER invoke an audio encoder. "accurate" mode re-encodes video only, for
frame-accurate boundaries, and always copies audio streams untouched
(-c:a copy). If the output container can't hold the source's audio codec
as-is, ffmpeg will fail with a clear error rather than this code silently
falling back to re-encoding audio - that only happens if the caller
explicitly opts in via allow_audio_reencode=True.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from app.core.timestamps import TimeRange


class FFmpegNotFoundError(RuntimeError):
    pass


class ExtractionError(RuntimeError):
    def __init__(self, message: str, cmd: list[str], stderr: str):
        super().__init__(message)
        self.cmd = cmd
        self.stderr = stderr


@dataclass(frozen=True)
class ExtractionResult:
    output_path: Path
    command: list[str]
    mode: str


def _ffmpeg_bin() -> str:
    binary = shutil.which("ffmpeg")
    if not binary:
        raise FFmpegNotFoundError(
            "ffmpeg was not found on PATH. Install it (e.g. BtbN Windows builds) "
            "and ensure it's on PATH."
        )
    return binary


def build_extract_command(
    source: str | Path,
    output: str | Path,
    time_range: TimeRange,
    mode: str = "accurate",
    ffmpeg_bin: str | None = None,
    allow_audio_reencode: bool = False,
) -> list[str]:
    """Build (but do not run) the ffmpeg command for extracting time_range from source.

    mode: "fast" uses stream copy (-c copy) for both video and audio;
    "accurate" re-encodes video only, for precise boundaries. Neither mode
    crops, scales, or adds filters.

    Audio is NEVER re-encoded, normalized, resampled, or remixed by
    default in either mode - "accurate" copies the original audio
    stream(s) with -c:a copy, exactly like "fast" does. If the output
    container genuinely cannot hold the source's audio codec, ffmpeg will
    fail loudly (see extract_clip) rather than this silently swapping in
    an encoder. Pass allow_audio_reencode=True only when the caller has
    explicitly decided that's acceptable for this extraction.
    """
    if mode not in ("fast", "accurate"):
        raise ValueError(f"mode must be 'fast' or 'accurate', got {mode!r}")

    ffmpeg_bin = ffmpeg_bin or _ffmpeg_bin()
    start = time_range.start
    duration = time_range.duration

    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", f"{start:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
    ]

    if mode == "fast":
        cmd += ["-c", "copy"]
    else:
        # Re-encode video only, for frame-accurate boundaries. Audio is
        # always copied untouched unless the caller explicitly opts into
        # re-encoding it (allow_audio_reencode=True) - never a silent default.
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "veryfast"]
        if allow_audio_reencode:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-c:a", "copy"]

    cmd += [str(output)]
    return cmd


def extract_clip(
    source: str | Path,
    output: str | Path,
    time_range: TimeRange,
    mode: str = "accurate",
    allow_audio_reencode: bool = False,
) -> ExtractionResult:
    """Run ffmpeg to extract time_range from source into output. Raises
    ExtractionError on non-zero exit rather than pretending it succeeded -
    including when -c:a copy fails because the output container can't
    hold the source audio codec (see build_extract_command's docstring:
    that failure is deliberately not caught-and-retried with an encoder)."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_extract_command(
        source, output, time_range, mode=mode, allow_audio_reencode=allow_audio_reencode
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)

    if proc.returncode != 0:
        raise ExtractionError(
            f"ffmpeg exited with code {proc.returncode} extracting "
            f"{time_range.start:.3f}-{time_range.end:.3f} from {source}",
            cmd=cmd,
            stderr=proc.stderr,
        )

    if not output.exists() or output.stat().st_size == 0:
        raise ExtractionError(
            f"ffmpeg reported success but no output file was produced at {output}",
            cmd=cmd,
            stderr=proc.stderr,
        )

    return ExtractionResult(output_path=output, command=cmd, mode=mode)
