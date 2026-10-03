import pytest

from app.core.timestamps import (
    TimeRange,
    apply_padding,
    srt_timestamp_to_seconds,
    seconds_to_srt_timestamp,
)


def test_srt_timestamp_to_seconds():
    assert srt_timestamp_to_seconds("00:41:12,300") == pytest.approx(2472.3)
    assert srt_timestamp_to_seconds("01:00:00,000") == 3600.0
    assert srt_timestamp_to_seconds("00:00:00.500") == pytest.approx(0.5)


def test_srt_timestamp_to_seconds_vtt_hour_omitting_form():
    # WebVTT allows MM:SS.mmm with no hours component.
    assert srt_timestamp_to_seconds("01:15.500") == pytest.approx(75.5)
    assert srt_timestamp_to_seconds("00:05.000") == pytest.approx(5.0)


def test_srt_timestamp_to_seconds_rejects_unrecognized_format():
    with pytest.raises(ValueError):
        srt_timestamp_to_seconds("not a timestamp")


def test_seconds_to_srt_timestamp_roundtrip():
    original = "00:41:12,300"
    seconds = srt_timestamp_to_seconds(original)
    assert seconds_to_srt_timestamp(seconds) == original


def test_apply_padding_basic():
    # from doc example: relevant 10.5 -> 15.2, padding 1.0 -> expected 9.5 -> 16.2
    relevant = TimeRange(start=10.5, end=15.2)
    padded = apply_padding(relevant, padding_before=1.0, padding_after=1.0)
    assert padded.start == pytest.approx(9.5)
    assert padded.end == pytest.approx(16.2)


def test_apply_padding_never_goes_below_zero():
    relevant = TimeRange(start=0.3, end=2.0)
    padded = apply_padding(relevant, padding_before=1.0, padding_after=1.0)
    assert padded.start == 0.0


def test_apply_padding_never_exceeds_movie_duration():
    relevant = TimeRange(start=98.0, end=99.5)
    padded = apply_padding(relevant, padding_before=1.0, padding_after=1.0, movie_duration=100.0)
    assert padded.end == 100.0


def test_apply_padding_zero_padding_is_noop():
    relevant = TimeRange(start=5.0, end=10.0)
    padded = apply_padding(relevant, padding_before=0.0, padding_after=0.0)
    assert padded.start == 5.0
    assert padded.end == 10.0


def test_time_range_rejects_negative_start():
    with pytest.raises(ValueError):
        TimeRange(start=-1.0, end=5.0)


def test_time_range_rejects_end_before_start():
    with pytest.raises(ValueError):
        TimeRange(start=5.0, end=2.0)
