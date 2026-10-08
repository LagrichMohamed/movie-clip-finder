import tempfile
from pathlib import Path

from app.project.manager import (
    create_project, get_project_paths, add_source, list_sources, read_source,
    next_source_id, set_narration, read_narration, find_single_file,
    read_project_config, ProjectFileError, VIDEO_EXTENSIONS,
)


def _make_file(path: Path, content: str = "x") -> Path:
    path.write_text(content)
    return path


def test_create_project_makes_all_subdirs():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        for d in (paths.narration_dir, paths.sources_dir, paths.analysis_dir,
                  paths.clips_dir, paths.clips_all_dir):
            assert d.exists() and d.is_dir()


def test_create_project_writes_project_yaml_with_defaults():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        config = read_project_config(paths)
        assert config["name"] == "proj"
        assert config["provider"]["preset"] == "gemini"
        assert config["context"]["window_seconds"] == 12


def test_create_project_idempotent_does_not_overwrite_yaml():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        paths.project_yaml.write_text("name: proj\ncustom: true\n")
        create_project(tmp, "proj")
        assert "custom: true" in paths.project_yaml.read_text()


def test_no_top_level_source_folder():
    """The old single-movie layout had a top-level source/ folder - the
    new layout must not create one; sources live under sources/source_NNN/."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        assert not (paths.root / "source").exists()
        assert not (paths.root / "input").exists()
        assert not (paths.root / "subtitles").exists()
        assert paths.sources_dir.exists()
        assert paths.narration_dir.exists()


# --- sources ---

def test_add_source_creates_source_yaml():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4")
        subs = _make_file(Path(tmp) / "m.srt")

        source = add_source(paths, name="My Movie", video_path=video, subtitles_path=subs)
        assert source.source_id == "source_001"
        assert paths.source_yaml("source_001").exists()


def test_add_source_rejects_missing_video():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        subs = _make_file(Path(tmp) / "m.srt")
        try:
            add_source(paths, name="X", video_path="/nope.mp4", subtitles_path=subs)
            assert False, "expected ProjectFileError"
        except ProjectFileError as e:
            assert "Video file not found" in str(e)


def test_add_source_rejects_missing_subtitles():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4")
        try:
            add_source(paths, name="X", video_path=video, subtitles_path="/nope.srt")
            assert False, "expected ProjectFileError"
        except ProjectFileError as e:
            assert "Subtitles file not found" in str(e)


def test_add_source_rejects_missing_transcript():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4")
        subs = _make_file(Path(tmp) / "m.srt")
        try:
            add_source(paths, name="X", video_path=video, subtitles_path=subs,
                       transcript_path="/nope.txt")
            assert False, "expected ProjectFileError"
        except ProjectFileError as e:
            assert "Transcript file not found" in str(e)


def test_add_source_with_transcript():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4")
        subs = _make_file(Path(tmp) / "m.srt")
        transcript = _make_file(Path(tmp) / "m.txt")

        source = add_source(paths, name="X", video_path=video, subtitles_path=subs,
                             transcript_path=transcript)
        assert source.transcript_path == str(transcript.resolve())

        reloaded = read_source(paths, "source_001")
        assert reloaded.transcript_path == str(transcript.resolve())


def test_source_ids_increment_sequentially():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4")
        subs = _make_file(Path(tmp) / "m.srt")

        assert next_source_id(paths) == "source_001"
        add_source(paths, name="A", video_path=video, subtitles_path=subs)
        assert next_source_id(paths) == "source_002"
        add_source(paths, name="B", video_path=video, subtitles_path=subs)
        assert next_source_id(paths) == "source_003"


def test_list_sources_empty_for_new_project():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        assert list_sources(paths) == []


def test_list_sources_ordered_by_source_id():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4")
        subs = _make_file(Path(tmp) / "m.srt")
        add_source(paths, name="First", video_path=video, subtitles_path=subs)
        add_source(paths, name="Second", video_path=video, subtitles_path=subs)
        add_source(paths, name="Third", video_path=video, subtitles_path=subs)

        sources = list_sources(paths)
        assert [s.name for s in sources] == ["First", "Second", "Third"]
        assert [s.source_id for s in sources] == ["source_001", "source_002", "source_003"]


def test_read_source_missing_raises():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        try:
            read_source(paths, "source_999")
            assert False, "expected ProjectFileError"
        except ProjectFileError:
            pass


def test_source_video_and_subtitles_referenced_not_copied():
    """Large files must be referenced by path, never copied into the
    project (per docs/ARCHITECTURE.md)."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        video = _make_file(Path(tmp) / "m.mp4", "big fake video content")
        subs = _make_file(Path(tmp) / "m.srt")

        add_source(paths, name="X", video_path=video, subtitles_path=subs)

        # no copy of the video should exist anywhere under the project root
        copies = list(paths.root.rglob("m.mp4"))
        assert copies == []


# --- narration ---

def test_set_and_read_narration():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        set_narration(paths, "Mara approaches the lighthouse.\nBram is trapped.")
        assert read_narration(paths) == "Mara approaches the lighthouse.\nBram is trapped."


def test_read_narration_before_set_raises():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        try:
            read_narration(paths)
            assert False, "expected ProjectFileError"
        except ProjectFileError:
            pass


# --- find_single_file ---

def test_find_single_file_finds_one():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_file(tmp_path / "script.txt")
        found = find_single_file(tmp_path, (".txt",), "script")
        assert found.name == "script.txt"


def test_find_single_file_ambiguous_raises():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _make_file(tmp_path / "a.txt")
        _make_file(tmp_path / "b.txt")
        try:
            find_single_file(tmp_path, (".txt",), "script")
            assert False, "expected ProjectFileError"
        except ProjectFileError as e:
            assert "Multiple" in str(e)


def test_default_project_config_has_candidates_per_beat_setting():
    with tempfile.TemporaryDirectory() as tmp:
        paths = create_project(tmp, "proj")
        config = read_project_config(paths)
        assert config["sync"]["candidates_per_beat"] == 3
        assert config["sync"]["min_clip_seconds"] == 1.5
