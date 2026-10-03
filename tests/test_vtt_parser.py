from app.subtitles.srt_parser import parse_subtitle

SAMPLE_VTT = """WEBVTT
Kind: captions
Language: en

1
00:00:01.000 --> 00:00:03.500
Mara approaches the lighthouse.

2
00:00:04.200 --> 00:00:06.800
Bram is trapped.
"""


def test_parse_vtt_basic():
    entries = parse_subtitle(SAMPLE_VTT)
    assert len(entries) == 2
    assert entries[0].start == 1.0
    assert entries[0].end == 3.5
    assert entries[0].text == "Mara approaches the lighthouse."


def test_parse_vtt_header_is_not_treated_as_content():
    entries = parse_subtitle(SAMPLE_VTT)
    for e in entries:
        assert "WEBVTT" not in e.text
        assert "Kind:" not in e.text


def test_parse_vtt_skips_note_blocks():
    vtt = "WEBVTT\n\nNOTE\nThis is a comment and must never appear as subtitle text.\n\n1\n00:00:01.000 --> 00:00:02.000\nReal line.\n"
    entries = parse_subtitle(vtt)
    assert len(entries) == 1
    assert entries[0].text == "Real line."
    assert "comment" not in entries[0].text


def test_parse_vtt_ignores_cue_settings_after_timestamp():
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000 align:start position:10% line:90%\nStyled line.\n"
    entries = parse_subtitle(vtt)
    assert len(entries) == 1
    assert entries[0].start == 1.0
    assert entries[0].end == 2.0
    assert entries[0].text == "Styled line."


def test_parse_vtt_hour_omitting_timestamps():
    # WebVTT allows MM:SS.mmm (no hours) - must not crash or misparse.
    vtt = "WEBVTT\n\n01:15.500 --> 01:18.200\nNo-hours cue.\n"
    entries = parse_subtitle(vtt)
    assert len(entries) == 1
    assert abs(entries[0].start - 75.5) < 1e-9
    assert abs(entries[0].end - 78.2) < 1e-9


def test_parse_vtt_non_numeric_cue_identifier():
    # VTT cue identifiers can be arbitrary text, unlike SRT's numeric-only
    # sequence numbers - must fall back to a positional sequence rather
    # than crashing on int(identifier).
    vtt = "WEBVTT\n\nintro-cue\n00:00:01.000 --> 00:00:02.000\nText here.\n"
    entries = parse_subtitle(vtt)
    assert len(entries) == 1
    assert entries[0].text == "Text here."


def test_parse_vtt_handles_crlf():
    vtt = SAMPLE_VTT.replace("\n", "\r\n")
    entries = parse_subtitle(vtt)
    assert len(entries) == 2


def test_parse_vtt_no_header_still_parses():
    # A .vtt file missing its header shouldn't be treated as fatally
    # malformed - the cue-block logic doesn't actually depend on it.
    vtt = "00:00:01.000 --> 00:00:02.000\nNo header at all.\n"
    entries = parse_subtitle(vtt)
    assert len(entries) == 1
    assert entries[0].text == "No header at all."


def test_parse_vtt_multiline_cue_text():
    vtt = "WEBVTT\n\n1\n00:00:01.000 --> 00:00:03.000\nLine one\nLine two\n"
    entries = parse_subtitle(vtt)
    assert entries[0].text == "Line one\nLine two"
