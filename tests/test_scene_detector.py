import shutil
import subprocess
import tempfile
from importlib.util import find_spec
from pathlib import Path

import pytest

from app.scenes.detector import detect_scenes, SceneDetectionError


needs_opencv = pytest.mark.skipif(
    find_spec("cv2") is None, reason="optional [scenes] extra not installed"
)


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _make_solid_color_clip(path: Path, color: str, duration: float) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:size=320x240:duration={duration}:rate=25",
         "-pix_fmt", "yuv420p", "-loglevel", "error", str(path)],
        check=True,
    )


def _concat_clips(clip_paths: list[Path], output_path: Path) -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")
        list_path = f.name
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-loglevel", "error", str(output_path)],
        check=True,
    )
    Path(list_path).unlink()


@needs_opencv
def test_detect_scenes_finds_single_hard_cut():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        red = tmp_path / "red.mp4"
        blue = tmp_path / "blue.mp4"
        combined = tmp_path / "combined.mp4"

        _make_solid_color_clip(red, "red", 5)
        _make_solid_color_clip(blue, "blue", 5)
        _concat_clips([red, blue], combined)

        scenes = detect_scenes(combined, analysis_fps=5.0)

        assert len(scenes) == 2
        assert abs(scenes[0].end - 5.0) < 0.5
        assert abs(scenes[1].start - 5.0) < 0.5
        assert scenes[0].index == 1
        assert scenes[1].index == 2


@needs_opencv
def test_detect_scenes_no_false_positive_on_continuous_footage():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video = tmp_path / "continuous.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=8:size=320x240:rate=25",
             "-pix_fmt", "yuv420p", "-loglevel", "error", str(video)],
            check=True,
        )

        scenes = detect_scenes(video, analysis_fps=5.0)
        assert len(scenes) == 1
        assert abs(scenes[0].start - 0.0) < 0.1
        assert abs(scenes[0].end - 8.0) < 0.5


@needs_opencv
def test_detect_scenes_finds_multiple_cuts_at_correct_boundaries():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        p1, p2, p3 = tmp_path / "p1.mp4", tmp_path / "p2.mp4", tmp_path / "p3.mp4"
        combined = tmp_path / "combined.mp4"

        _make_solid_color_clip(p1, "red", 3)
        _make_solid_color_clip(p2, "green", 4)
        _make_solid_color_clip(p3, "yellow", 2)
        _concat_clips([p1, p2, p3], combined)

        scenes = detect_scenes(combined, analysis_fps=5.0)

        assert len(scenes) == 3
        assert abs(scenes[0].end - 3.0) < 0.5
        assert abs(scenes[1].start - 3.0) < 0.5
        assert abs(scenes[1].end - 7.0) < 0.5
        assert abs(scenes[2].start - 7.0) < 0.5
        # scenes are contiguous - no gaps, no overlaps
        for i in range(len(scenes) - 1):
            assert scenes[i].end == scenes[i + 1].start


@needs_opencv
def test_detect_scenes_min_scene_len_prevents_tiny_fragments():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg on PATH)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        red = tmp_path / "red.mp4"
        blue = tmp_path / "blue.mp4"
        combined = tmp_path / "combined.mp4"
        _make_solid_color_clip(red, "red", 5)
        _make_solid_color_clip(blue, "blue", 5)
        _concat_clips([red, blue], combined)

        # An absurdly large min_scene_len should suppress the cut entirely
        scenes = detect_scenes(combined, analysis_fps=5.0, min_scene_len=100.0)
        assert len(scenes) == 1


def test_detect_scenes_raises_on_missing_file():
    try:
        detect_scenes("/definitely/does/not/exist.mp4")
        assert False, "expected SceneDetectionError"
    except SceneDetectionError:
        pass


@needs_opencv
def test_detect_scenes_scene_duration_property():
    if not _has_ffmpeg():
        print("SKIP (no ffmpeg on PATH)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video = tmp_path / "v.mp4"
        _make_solid_color_clip(video, "red", 4)
        scenes = detect_scenes(video, analysis_fps=5.0)
        assert len(scenes) == 1
        assert abs(scenes[0].duration - 4.0) < 0.5


def test_detect_scenes_missing_opencv_raises_clear_error():
    """Simulates opencv/numpy not being installed - detect_scenes must
    fail with a clear, actionable SceneDetectionError, not an ImportError
    leaking out, and must not affect anything else in the project (the
    import is deferred inside the function, not at module load time)."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("cv2", "numpy"):
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = fake_import
    try:
        try:
            detect_scenes("/tmp/whatever.mp4")
            assert False, "expected SceneDetectionError"
        except SceneDetectionError as e:
            assert "opencv-python" in str(e)
            assert "pip install" in str(e)
    finally:
        builtins.__import__ = real_import
