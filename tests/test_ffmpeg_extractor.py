import shutil
import subprocess
import tempfile
from pathlib import Path

from app.core.timestamps import TimeRange
from app.extraction.ffmpeg_extractor import build_extract_command, extract_clip, ExtractionError


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _probe_audio_codec(path: Path) -> str:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return proc.stdout.strip()


def _make_mp3_audio_source(path: Path, duration: int = 10) -> None:
    subprocess.run(
        ["ffmpeg", "-y",
         "-f", "lavfi", "-i", f"testsrc=duration={duration}:size=320x240:rate=25",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
         "-c:v", "libx264", "-c:a", "libmp3lame", "-b:a", "128k",
         "-shortest", "-loglevel", "error", str(path)],
        check=True,
    )


# --- build_extract_command: pure logic, no ffmpeg execution needed ---

def test_accurate_mode_copies_audio_by_default():
    cmd = build_extract_command(
        "in.mp4", "out.mp4", TimeRange(start=1.0, end=3.0), mode="accurate",
        ffmpeg_bin="ffmpeg",
    )
    assert "-c:a" in cmd
    idx = cmd.index("-c:a")
    assert cmd[idx + 1] == "copy"
    # never contains an audio encoder in the default path
    assert "aac" not in cmd
    assert "libmp3lame" not in cmd


def test_accurate_mode_reencodes_video_only():
    cmd = build_extract_command(
        "in.mp4", "out.mp4", TimeRange(start=1.0, end=3.0), mode="accurate",
        ffmpeg_bin="ffmpeg",
    )
    assert "-c:v" in cmd
    idx = cmd.index("-c:v")
    assert cmd[idx + 1] == "libx264"


def test_accurate_mode_allow_audio_reencode_opts_in_explicitly():
    cmd = build_extract_command(
        "in.mp4", "out.mp4", TimeRange(start=1.0, end=3.0), mode="accurate",
        ffmpeg_bin="ffmpeg", allow_audio_reencode=True,
    )
    idx = cmd.index("-c:a")
    assert cmd[idx + 1] == "aac"


def test_fast_mode_copies_everything():
    cmd = build_extract_command(
        "in.mp4", "out.mp4", TimeRange(start=1.0, end=3.0), mode="fast",
        ffmpeg_bin="ffmpeg",
    )
    assert "-c" in cmd
    idx = cmd.index("-c")
    assert cmd[idx + 1] == "copy"
    assert "-c:a" not in cmd  # fast mode uses a single blanket -c copy


def test_fast_mode_ignores_allow_audio_reencode():
    # allow_audio_reencode only affects accurate mode - fast mode always
    # copies both streams, there's nothing to opt into re-encoding.
    cmd = build_extract_command(
        "in.mp4", "out.mp4", TimeRange(start=1.0, end=3.0), mode="fast",
        ffmpeg_bin="ffmpeg", allow_audio_reencode=True,
    )
    assert "aac" not in cmd


# --- real ffmpeg verification: audio must actually survive unchanged ---

def test_extract_clip_accurate_mode_preserves_source_audio_codec():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg/ffprobe on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.mp4"
        output = tmp_path / "clip.mp4"
        _make_mp3_audio_source(source)

        assert _probe_audio_codec(source) == "mp3"

        extract_clip(source, output, TimeRange(start=2.0, end=5.0), mode="accurate")

        # The whole point of the fix: accurate mode must not silently
        # convert mp3 -> aac. If this ever says "aac", the regression is back.
        assert _probe_audio_codec(output) == "mp3"


def test_extract_clip_accurate_mode_with_allow_audio_reencode_produces_aac():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg/ffprobe on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.mp4"
        output = tmp_path / "clip.mp4"
        _make_mp3_audio_source(source)

        extract_clip(
            source, output, TimeRange(start=2.0, end=5.0), mode="accurate",
            allow_audio_reencode=True,
        )
        assert _probe_audio_codec(output) == "aac"


def test_extract_clip_fast_mode_preserves_source_audio_codec():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg/ffprobe on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / "source.mp4"
        output = tmp_path / "clip.mp4"
        _make_mp3_audio_source(source)

        extract_clip(source, output, TimeRange(start=2.0, end=5.0), mode="fast")
        assert _probe_audio_codec(output) == "mp3"
