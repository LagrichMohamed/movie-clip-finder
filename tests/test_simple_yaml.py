from app.config.simple_yaml import dump, load, SimpleYamlError


def test_roundtrip_source_yaml_shape():
    data = {
        "id": "source_001",
        "name": "the_last_lighthouse",
        "video": "/path/to/movie.mkv",
        "subtitles": {"file": "/path/to/movie.en.srt", "language": "en"},
        "transcript": {"file": "/path/to/movie.transcript.txt", "language": "en"},
    }
    assert load(dump(data)) == data


def test_roundtrip_without_optional_transcript_block():
    data = {"id": "source_002", "name": "x", "video": "/m.mp4",
            "subtitles": {"file": "/s.srt", "language": "en"}}
    text = dump(data)
    assert "transcript" not in text
    assert load(text) == data


def test_roundtrip_project_yaml_shape():
    data = {
        "name": "lighthouse_short_001",
        "provider": {"preset": "gemini", "api_key_env": "GEMINI_API_KEY"},
        "extraction": {"padding_before": 1.0, "padding_after": 1.0, "mode": "accurate"},
        "context": {"window_seconds": 12, "overlap_seconds": 6},
    }
    assert load(dump(data)) == data


def test_scalar_types_preserved():
    data = {"a_string": "hello", "an_int": 5, "a_float": 1.5, "a_bool": True, "a_null": None}
    result = load(dump(data))
    assert result["a_string"] == "hello"
    assert result["an_int"] == 5 and isinstance(result["an_int"], int)
    assert result["a_float"] == 1.5
    assert result["a_bool"] is True
    assert result["a_null"] is None


def test_value_with_colon_gets_quoted_and_survives_roundtrip():
    data = {"note": "ratio 16:9 widescreen"}
    text = dump(data)
    assert load(text) == data


def test_ignores_blank_lines_and_comments():
    text = "name: proj\n\n# a comment\nprovider:\n  preset: gemini\n"
    result = load(text)
    assert result == {"name": "proj", "provider": {"preset": "gemini"}}


def test_rejects_tabs():
    try:
        load("name: proj\n\tpreset: gemini\n")
        assert False, "expected SimpleYamlError"
    except SimpleYamlError:
        pass


def test_rejects_more_than_one_level_of_nesting():
    try:
        dump({"a": {"b": {"c": 1}}})
        assert False, "expected SimpleYamlError"
    except SimpleYamlError:
        pass


def test_rejects_malformed_line():
    try:
        load("this line has no colon\n")
        assert False, "expected SimpleYamlError"
    except SimpleYamlError:
        pass


def test_indented_line_without_preceding_key_rejected():
    try:
        load("  orphan: value\n")
        assert False, "expected SimpleYamlError"
    except SimpleYamlError:
        pass
