from app.subtitles.sync import (
    SyncAnchor,
    duration_sanity_check,
    detect_fps_mismatch,
    offset_from_anchors,
)


# --- SyncAnchor ---

def test_sync_anchor_offset_positive_when_actual_later():
    a = SyncAnchor(subtitle_timestamp=100.0, actual_timestamp=101.8)
    assert abs(a.offset - 1.8) < 1e-9


def test_sync_anchor_offset_negative_when_actual_earlier():
    a = SyncAnchor(subtitle_timestamp=100.0, actual_timestamp=98.5)
    assert abs(a.offset - (-1.5)) < 1e-9


# --- duration_sanity_check ---

def test_duration_check_within_tolerance():
    result = duration_sanity_check(video_duration=5892.0, subtitle_last_end=5890.0, tolerance=5.0)
    assert result.confidence == 0.5
    assert result.offset == 0.0
    assert "WARNING" not in result.notes


def test_duration_check_outside_tolerance():
    result = duration_sanity_check(video_duration=5892.0, subtitle_last_end=5700.0, tolerance=5.0)
    assert result.confidence == 0.0
    assert "WARNING" in result.notes


def test_duration_check_rejects_negative():
    try:
        duration_sanity_check(video_duration=-1.0, subtitle_last_end=10.0)
        assert False, "expected ValueError"
    except ValueError:
        pass


# --- detect_fps_mismatch ---

def test_fps_mismatch_detected():
    result = detect_fps_mismatch(video_fps=25.0, subtitle_fps=23.976)
    assert result is not None
    scale, note = result
    assert abs(scale - (25.0 / 23.976)) < 1e-6
    assert "FPS" in note


def test_fps_mismatch_none_when_equal():
    assert detect_fps_mismatch(video_fps=23.976, subtitle_fps=23.976) is None


def test_fps_mismatch_none_when_within_tolerance():
    assert detect_fps_mismatch(video_fps=23.976, subtitle_fps=23.98, tolerance=0.01) is None


def test_fps_mismatch_none_when_either_missing():
    assert detect_fps_mismatch(video_fps=None, subtitle_fps=23.976) is None
    assert detect_fps_mismatch(video_fps=25.0, subtitle_fps=None) is None


# --- offset_from_anchors ---

def test_offset_from_single_anchor():
    result = offset_from_anchors([SyncAnchor(100.0, 101.8)])
    assert abs(result.offset - 1.8) < 1e-9
    assert result.method == "single_anchor"
    assert result.confidence == 0.6


def test_offset_from_agreeing_anchors():
    anchors = [SyncAnchor(100.0, 101.8), SyncAnchor(4000.0, 4001.9)]
    result = offset_from_anchors(anchors)
    assert result.method == "multi_anchor"
    assert result.confidence == 0.9
    assert abs(result.offset - 1.85) < 1e-9


def test_offset_from_disagreeing_anchors_flags_drift():
    anchors = [SyncAnchor(100.0, 101.0), SyncAnchor(4000.0, 4003.5)]
    result = offset_from_anchors(anchors)
    assert result.confidence == 0.3
    assert "drift" in result.notes


def test_offset_from_anchors_requires_at_least_one():
    try:
        offset_from_anchors([])
        assert False, "expected ValueError"
    except ValueError:
        pass
