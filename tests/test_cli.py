"""End-to-end tests of the CLI surface with a fake AI provider (no network,
no FFmpeg needed): project create -> source add -> narration set -> config
-> sync -> extract."""
import contextlib
import io
import tempfile
from pathlib import Path
from unittest import mock

import main as cli
from app.ai.provider import AIProvider, SyncCandidate
from app.database import db
from app.extraction.ffmpeg_extractor import ExtractionResult
from app.project.manager import get_project_paths

SRT = (
    "1\n00:00:01,000 --> 00:00:03,000\nMara approaches the lighthouse.\n\n"
    "2\n00:00:10,000 --> 00:00:12,000\nBram is trapped.\n"
)


class RecordingProvider(AIProvider):
    def __init__(self):
        self.requested = []

    def create_beats(self, narration):
        return ["Mara approaches the lighthouse.", "Bram is trapped."]

    def synchronize_beats_batch(self, beats, source_context, max_candidates_per_beat=3):
        self.requested.append(max_candidates_per_beat)
        # plenty of distinct, non-overlapping candidates per beat
        return {
            b.beat_index: [
                SyncCandidate(start=100.0 * b.beat_index + 10 * k, end=100.0 * b.beat_index + 10 * k + 4,
                              confidence=round(0.9 - 0.1 * k, 2), reason="fake")
                for k in range(max_candidates_per_beat)
            ]
            for b in beats
        }


def _run(projects_dir, *argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv) + (["--projects-dir", str(projects_dir)] if argv[0] != "extract-raw" else []))
    return code, out.getvalue() + err.getvalue()


def _make_project(tmp):
    tmp = Path(tmp)
    projects = tmp / "projects"
    video = tmp / "movie.mp4"
    video.write_bytes(b"not a real video")
    subs = tmp / "movie.srt"
    subs.write_text(SRT, encoding="utf-8")
    narration = tmp / "narration.txt"
    narration.write_text("Mara approaches the lighthouse. Bram is trapped.", encoding="utf-8")

    assert _run(projects, "project", "create", "p")[0] == 0
    assert _run(projects, "source", "add", "--project", "p", "--video", str(video),
                "--subtitles", str(subs), "--name", "Movie")[0] == 0
    assert _run(projects, "narration", "set", "--project", "p", str(narration))[0] == 0
    return projects


def _sync(projects, provider, *extra):
    with mock.patch.object(cli, "_build_provider", return_value=(provider, "fake", "fake-model")):
        return _run(projects, "sync", "--project", "p", *extra)


def _stored_counts(projects):
    paths = get_project_paths(projects, "p")
    with db.open_db(paths.db_path) as conn:
        return [len(db.get_search_candidates_for_beat(conn, b.id)) for b in db.get_narration_beats(conn)]


def test_default_is_three_candidates_per_beat():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        provider = RecordingProvider()
        code, _ = _sync(projects, provider)
        assert code == 0
        assert provider.requested == [5]          # 3 wanted + 2 headroom
        assert _stored_counts(projects) == [3, 3]


def test_project_setting_controls_candidates_per_beat():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        assert _run(projects, "config", "--project", "p", "--candidates-per-beat", "2")[0] == 0
        provider = RecordingProvider()
        _sync(projects, provider)
        assert provider.requested == [4]
        assert _stored_counts(projects) == [2, 2]


def test_sync_flag_overrides_project_setting():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        _run(projects, "config", "--project", "p", "--candidates-per-beat", "2")
        provider = RecordingProvider()
        _sync(projects, provider, "--candidates-per-beat", "1")
        assert provider.requested == [3]
        assert _stored_counts(projects) == [1, 1]


def test_config_rejects_zero_candidates_per_beat():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        code, output = _run(projects, "config", "--project", "p", "--candidates-per-beat", "0")
        assert code == 1
        assert "at least 1" in output


def test_sync_rejects_invalid_candidates_per_beat_flag():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        code, output = _sync(projects, RecordingProvider(), "--candidates-per-beat", "0")
        assert code == 1


def test_sync_makes_one_request_per_source_regardless_of_beat_count():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        provider = RecordingProvider()
        _sync(projects, provider)
        assert len(provider.requested) == 1   # 2 beats, 1 source -> 1 request


def _fake_extract(source, output, time_range, mode="accurate", allow_audio_reencode=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"clip")
    return ExtractionResult(output_path=output, command=["ffmpeg"], mode=mode)


def test_extract_exports_every_candidate_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        _sync(projects, RecordingProvider())
        with mock.patch("app.pipeline.export.extract_clip", side_effect=_fake_extract):
            code, _ = _run(projects, "extract", "--project", "p")
        assert code == 0
        paths = get_project_paths(projects, "p")
        assert len(list(paths.clips_dir.rglob("*.mp4"))) == 6      # 2 beats x 3 candidates
        assert len(list(paths.clips_all_dir.glob("*.mp4"))) == 6


def test_extract_top_keeps_only_the_highest_confidence_per_beat():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        _sync(projects, RecordingProvider())
        with mock.patch("app.pipeline.export.extract_clip", side_effect=_fake_extract):
            code, _ = _run(projects, "extract", "--project", "p", "--top", "1")
        assert code == 0
        paths = get_project_paths(projects, "p")
        assert len(list(paths.clips_dir.rglob("*.mp4"))) == 2      # one per beat
        import json
        manifest = json.loads(paths.manifest_path.read_text())
        assert all(entry["retrieval"]["confidence"] == 0.9 for entry in manifest["clips"])


def test_extract_rejects_top_below_one():
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        _sync(projects, RecordingProvider())
        code, output = _run(projects, "extract", "--project", "p", "--top", "0")
        assert code == 1
        assert "--top must be at least 1" in output


def test_applied_subtitle_offset_shifts_exported_clip_timestamps():
    import json
    with tempfile.TemporaryDirectory() as tmp:
        projects = _make_project(tmp)
        _sync(projects, RecordingProvider())
        paths = get_project_paths(projects, "p")
        with db.open_db(paths.db_path) as conn:
            db.set_subtitle_offset(conn, source_id="source_001", offset=2.5, confidence=0.9)
        with mock.patch("app.pipeline.export.extract_clip", side_effect=_fake_extract):
            assert _run(projects, "extract", "--project", "p", "--top", "1")[0] == 0
        manifest = json.loads(paths.manifest_path.read_text())
        beat1 = next(e for e in manifest["clips"] if e["beat_id"] == 1)
        assert beat1["source"]["relevant_start"] == 102.5     # stored 100.0 + 2.5
        assert beat1["source"]["relevant_end"] == 106.5       # stored 104.0 + 2.5
