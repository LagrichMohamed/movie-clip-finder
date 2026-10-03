import json
import tempfile
from pathlib import Path
from unittest import mock

from app.extraction.ffmpeg_extractor import ExtractionResult
from app.pipeline import export as export_mod
from app.pipeline.export import (
    CandidateToExport,
    export_candidates_to_clips,
    flatten_clips_into_collection_folder,
)


def _fake_extract_clip(source, output, time_range, mode="accurate", allow_audio_reencode=False):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"fake mp4 bytes")
    return ExtractionResult(output_path=output, command=["ffmpeg", "fake"], mode=mode)


def _candidate(**overrides):
    defaults = dict(
        beat_id=1, narration="A beat.", source_id="source_001", video_path="/movies/a.mkv",
        source_duration=100.0, candidate_index=1, relevant_start=10.0, relevant_end=12.0,
        confidence=0.9,
    )
    defaults.update(overrides)
    return CandidateToExport(**defaults)


def test_export_creates_beat_and_source_qualified_filenames():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        candidates = [
            _candidate(beat_id=1, source_id="source_001", candidate_index=1),
            _candidate(beat_id=1, source_id="source_002", candidate_index=1),
            _candidate(beat_id=2, source_id="source_001", candidate_index=1),
        ]
        with mock.patch.object(export_mod, "extract_clip", side_effect=_fake_extract_clip):
            result = export_candidates_to_clips(candidates, clips_dir=clips_dir)

        assert len(result.output_paths) == 3
        assert (clips_dir / "beat_001" / "source_001_candidate_01.mp4").exists()
        assert (clips_dir / "beat_001" / "source_002_candidate_01.mp4").exists()
        assert (clips_dir / "beat_002" / "source_001_candidate_01.mp4").exists()


def test_export_applies_padding_and_clamps_to_duration():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        candidates = [_candidate(relevant_start=0.3, relevant_end=99.8, source_duration=100.0)]
        with mock.patch.object(export_mod, "extract_clip", side_effect=_fake_extract_clip):
            result = export_candidates_to_clips(candidates, clips_dir=clips_dir, padding_before=1.0, padding_after=1.0)

        entry = result.entries[0]
        assert entry.export_start == 0.0     # clamped, never negative
        assert entry.export_end == 100.0     # clamped to source_duration


def test_export_flags_but_still_exports_long_candidates():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        candidates = [_candidate(relevant_start=0.0, relevant_end=60.0)]
        with mock.patch.object(export_mod, "extract_clip", side_effect=_fake_extract_clip):
            result = export_candidates_to_clips(candidates, clips_dir=clips_dir, max_candidate_duration=5.0)

        assert len(result.output_paths) == 1  # still exported
        assert len(result.warnings) == 1
        assert "exceeds recommended duration" in result.warnings[0].message


def test_export_continues_after_one_candidate_fails():
    from app.extraction.ffmpeg_extractor import ExtractionError

    def flaky_extract(source, output, time_range, mode="accurate", allow_audio_reencode=False):
        if "source_002" in str(output):
            raise ExtractionError("simulated failure", cmd=["ffmpeg"], stderr="boom")
        return _fake_extract_clip(source, output, time_range, mode, allow_audio_reencode)

    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        candidates = [
            _candidate(beat_id=1, source_id="source_001"),
            _candidate(beat_id=1, source_id="source_002"),
        ]
        with mock.patch.object(export_mod, "extract_clip", side_effect=flaky_extract):
            result = export_candidates_to_clips(candidates, clips_dir=clips_dir)

        assert len(result.output_paths) == 1
        assert len(result.errors) == 1
        assert "source_002" in result.errors[0].clip_id


def test_manifest_schema_matches_design_doc():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        candidates = [_candidate(
            beat_id=3, narration="Mara realizes that Bram is trapped.",
            source_id="source_001", video_path="movie.mkv", source_duration=5900.0,
            relevant_start=4382.5, relevant_end=4387.7, confidence=0.92,
        )]
        with mock.patch.object(export_mod, "extract_clip", side_effect=_fake_extract_clip):
            result = export_candidates_to_clips(candidates, clips_dir=clips_dir, padding_before=1.0, padding_after=1.0)

        manifest_path = Path(tmp) / "manifest.json"
        result.write_manifest(manifest_path)
        manifest = json.loads(manifest_path.read_text())

        entry = manifest["clips"][0]
        assert entry["clip_id"] == "beat_003_source_001_candidate_01"
        assert entry["beat_id"] == 3
        assert entry["narration"] == "Mara realizes that Bram is trapped."
        assert entry["source"]["source_id"] == "source_001"
        assert entry["source"]["video"] == "movie.mkv"
        assert entry["source"]["relevant_start"] == 4382.5
        assert entry["source"]["relevant_end"] == 4387.7
        assert entry["source"]["export_start"] == 4381.5
        assert entry["source"]["export_end"] == 4388.7
        assert entry["retrieval"]["confidence"] == 0.92
        assert entry["clip_file"] == "clips/beat_003/source_001_candidate_01.mp4"


def test_manifest_confidence_none_when_missing():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        candidates = [_candidate(confidence=None)]
        with mock.patch.object(export_mod, "extract_clip", side_effect=_fake_extract_clip):
            result = export_candidates_to_clips(candidates, clips_dir=clips_dir)
        assert result.entries[0].to_dict()["retrieval"]["confidence"] is None


# --- clips_all flatten pass ---

def test_flatten_clips_into_collection_folder():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        clips_all_dir = Path(tmp) / "clips_all"
        (clips_dir / "beat_001").mkdir(parents=True)
        (clips_dir / "beat_002").mkdir(parents=True)
        (clips_dir / "beat_001" / "source_001_candidate_01.mp4").write_bytes(b"a")
        (clips_dir / "beat_001" / "source_002_candidate_01.mp4").write_bytes(b"b")
        (clips_dir / "beat_002" / "source_001_candidate_01.mp4").write_bytes(b"c")

        count = flatten_clips_into_collection_folder(clips_dir, clips_all_dir)
        assert count == 3

        flat_names = sorted(f.name for f in clips_all_dir.iterdir())
        assert flat_names == [
            "beat_001_source_001_candidate_01.mp4",
            "beat_001_source_002_candidate_01.mp4",
            "beat_002_source_001_candidate_01.mp4",
        ]


def test_flatten_is_a_copy_not_a_move():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "clips"
        clips_all_dir = Path(tmp) / "clips_all"
        (clips_dir / "beat_001").mkdir(parents=True)
        original = clips_dir / "beat_001" / "source_001_candidate_01.mp4"
        original.write_bytes(b"data")

        flatten_clips_into_collection_folder(clips_dir, clips_all_dir)
        assert original.exists()  # structured clips/ untouched


def test_flatten_handles_missing_clips_dir():
    with tempfile.TemporaryDirectory() as tmp:
        clips_dir = Path(tmp) / "does_not_exist"
        clips_all_dir = Path(tmp) / "clips_all"
        count = flatten_clips_into_collection_folder(clips_dir, clips_all_dir)
        assert count == 0
