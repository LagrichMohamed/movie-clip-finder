import json

from app.ai.openai_compatible import OpenAICompatibleProvider, _parse_beats_response, _parse_sync_response
from app.ai.provider import AIProviderError, Beat, SourceContext


# --- _parse_beats_response ---

def test_parse_beats_response_plain_array():
    raw = json.dumps(["Beat one.", "Beat two."])
    result = _parse_beats_response(raw)
    assert result == ["Beat one.", "Beat two."]


def test_parse_beats_response_strips_markdown_fence():
    raw = "```json\n" + json.dumps(["Beat one."]) + "\n```"
    result = _parse_beats_response(raw)
    assert result == ["Beat one."]


def test_parse_beats_response_rejects_empty_array():
    try:
        _parse_beats_response(json.dumps([]))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_beats_response_rejects_non_array():
    try:
        _parse_beats_response(json.dumps({"beats": ["x"]}))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_beats_response_rejects_non_string_items():
    try:
        _parse_beats_response(json.dumps(["ok", 123]))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_beats_response_rejects_blank_string_items():
    try:
        _parse_beats_response(json.dumps(["ok", "   "]))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_beats_response_rejects_invalid_json():
    try:
        _parse_beats_response("not json {{{")
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


# --- _parse_sync_response ---

def test_parse_sync_response_valid_candidates():
    raw = json.dumps({"candidates": [
        {"start": 10.0, "end": 15.0, "confidence": 0.9, "reason": "matches dialogue"},
        {"start": 40.0, "end": 42.5, "confidence": 0.4, "reason": "weaker match"},
    ]})
    result = _parse_sync_response(raw)
    assert len(result) == 2
    assert result[0].start == 10.0 and result[0].end == 15.0
    assert result[0].confidence == 0.9
    assert result[0].reason == "matches dialogue"


def test_parse_sync_response_empty_candidates_is_valid():
    raw = json.dumps({"candidates": []})
    result = _parse_sync_response(raw)
    assert result == []


def test_parse_sync_response_strips_markdown_fence():
    raw = "```json\n" + json.dumps({"candidates": []}) + "\n```"
    assert _parse_sync_response(raw) == []


def test_parse_sync_response_rejects_missing_candidates_key():
    try:
        _parse_sync_response(json.dumps({"results": []}))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_rejects_candidates_not_a_list():
    try:
        _parse_sync_response(json.dumps({"candidates": "none"}))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_rejects_missing_field():
    raw = json.dumps({"candidates": [{"start": 1.0, "end": 2.0, "confidence": 0.5}]})  # no reason
    try:
        _parse_sync_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_rejects_end_before_start():
    raw = json.dumps({"candidates": [{"start": 10.0, "end": 5.0, "confidence": 0.5, "reason": "x"}]})
    try:
        _parse_sync_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_rejects_confidence_out_of_range():
    raw = json.dumps({"candidates": [{"start": 1.0, "end": 2.0, "confidence": 1.5, "reason": "x"}]})
    try:
        _parse_sync_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_rejects_non_numeric_timestamps():
    raw = json.dumps({"candidates": [{"start": "ten", "end": 5.0, "confidence": 0.5, "reason": "x"}]})
    try:
        _parse_sync_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_rejects_blank_reason():
    raw = json.dumps({"candidates": [{"start": 1.0, "end": 2.0, "confidence": 0.5, "reason": "  "}]})
    try:
        _parse_sync_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_response_invalid_json_rejected():
    try:
        _parse_sync_response("not json at all {{{")
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


# --- provider integration (mocked HTTP) ---

def test_create_beats_uses_chat_completion():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    captured = {}

    def fake_chat_completion(self, payload):
        captured.update(payload)
        return json.dumps(["Beat one.", "Beat two."])

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)
    beats = provider.create_beats("Some narration text.")
    assert beats == ["Beat one.", "Beat two."]
    assert captured["model"] == "test-model"
    assert captured["messages"][1]["content"] == "Some narration text."


def test_create_beats_rejects_empty_narration():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    try:
        provider.create_beats("   ")
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_synchronize_beat_uses_chat_completion_with_context():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    captured = {}

    def fake_chat_completion(self, payload):
        captured.update(payload)
        return json.dumps({"candidates": [{"start": 5.0, "end": 8.0, "confidence": 0.8, "reason": "matches"}]})

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)

    beat = Beat(beat_index=1, narration="Mara approaches the lighthouse.")
    context = SourceContext(
        source_id="source_001", source_name="The Last Lighthouse",
        subtitle_context="[5.0s] Mara approaches the lighthouse.",
        transcript_excerpt="EXT. HARBOUR - DAY\nMara kneels beside the boat.",
    )
    results = provider.synchronize_beat(beat, context)

    assert len(results) == 1
    assert results[0].start == 5.0 and results[0].confidence == 0.8

    user_message = captured["messages"][1]["content"]
    assert "Mara approaches the lighthouse." in user_message
    assert "source_001" in user_message
    assert "[5.0s]" in user_message
    assert "EXT. HARBOUR - DAY" in user_message


def test_synchronize_beat_without_transcript():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    captured = {}

    def fake_chat_completion(self, payload):
        captured.update(payload)
        return json.dumps({"candidates": []})

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)

    beat = Beat(beat_index=1, narration="A moment with no transcript available.")
    context = SourceContext(source_id="source_001", source_name="X", subtitle_context="[1.0s] hi")
    results = provider.synchronize_beat(beat, context)
    assert results == []
    assert "TRANSCRIPT EXCERPT" not in captured["messages"][1]["content"]


def test_api_key_env_missing_raises():
    import os
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="test-model",
        api_key_env="DEFINITELY_NOT_SET_ENV_VAR_XYZ",
    )
    os.environ.pop("DEFINITELY_NOT_SET_ENV_VAR_XYZ", None)
    try:
        provider._api_key()
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_api_key_env_none_returns_none():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    assert provider._api_key() is None
