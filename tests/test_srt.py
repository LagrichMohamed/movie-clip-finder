from app.subtitles.srt_parser import parse_srt, search_entries

SAMPLE_SRT = """1
00:41:12,300 --> 00:41:15,100
You can't stay here.

2
00:41:15,500 --> 00:41:18,700
It's too dangerous.

3
00:42:01,000 --> 00:42:04,250
Mara, watch out for Bram!
"""


def test_parse_srt_basic():
    entries = parse_srt(SAMPLE_SRT)
    assert len(entries) == 3
    assert entries[0].sequence == 1
    assert entries[0].start == 2472.3
    assert entries[0].end == 2475.1
    assert entries[0].text == "You can't stay here."


def test_parse_srt_multiline_text():
    srt = "1\n00:00:01,000 --> 00:00:03,000\nLine one\nLine two\n"
    entries = parse_srt(srt)
    assert len(entries) == 1
    assert entries[0].text == "Line one\nLine two"


def test_parse_srt_handles_crlf():
    srt = SAMPLE_SRT.replace("\n", "\r\n")
    entries = parse_srt(srt)
    assert len(entries) == 3


def test_search_entries_case_insensitive():
    entries = parse_srt(SAMPLE_SRT)
    matches = search_entries(entries, ["mara", "bram"])
    assert len(matches) == 1
    assert "Bram" in matches[0].text


def test_search_entries_empty_keywords_returns_empty():
    entries = parse_srt(SAMPLE_SRT)
    assert search_entries(entries, []) == []


def test_parse_srt_skips_malformed_block():
    srt = SAMPLE_SRT + "\n\ngarbage block with no timestamps\n"
    entries = parse_srt(srt)
    assert len(entries) == 3  # malformed trailing block ignored, not guessed
