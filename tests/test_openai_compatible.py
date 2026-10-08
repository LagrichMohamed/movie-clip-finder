import json

from app.ai.openai_compatible import (
    OpenAICompatibleProvider,
    _parse_beats_response,
    _parse_sync_batch_response,
)
from app.ai.provider import AIProviderError, Beat, SourceContext


# --- _parse_beats_response ---

def test_parse_beats_response_plain_array():
    raw = json.dumps(["Beat one.", "Beat two."])
    assert _parse_beats_response(raw) == ["Beat one.", "Beat two."]


def test_parse_beats_response_strips_markdown_fence():
    raw = "```json\n" + json.dumps(["Beat one."]) + "\n```"
    assert _parse_beats_response(raw) == ["Beat one."]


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


# --- _parse_sync_batch_response ---

def test_parse_sync_batch_response_valid_multi_beat():
    raw = json.dumps({"results": [
        {"beat_index": 1, "candidates": [
            {"start": 10.0, "end": 15.0, "confidence": 0.9, "reason": "matches dialogue"},
        ]},
        {"beat_index": 2, "candidates": [
            {"start": 40.0, "end": 42.5, "confidence": 0.2, "reason": "weak best guess"},
        ]},
    ]})
    result = _parse_sync_batch_response(raw)
    assert set(result.keys()) == {1, 2}
    assert result[1][0].confidence == 0.9
    assert result[2][0].confidence == 0.2
    assert result[2][0].reason == "weak best guess"


def test_parse_sync_batch_response_multiple_candidates_per_beat():
    raw = json.dumps({"results": [
        {"beat_index": 1, "candidates": [
            {"start": 10.0, "end": 15.0, "confidence": 0.9, "reason": "best"},
            {"start": 50.0, "end": 52.0, "confidence": 0.4, "reason": "second best"},
        ]},
    ]})
    result = _parse_sync_batch_response(raw)
    assert len(result[1]) == 2
    assert result[1][0].confidence == 0.9
    assert result[1][1].confidence == 0.4


def test_parse_sync_batch_response_empty_candidates_for_a_beat_is_valid():
    raw = json.dumps({"results": [{"beat_index": 1, "candidates": []}]})
    result = _parse_sync_batch_response(raw)
    assert result[1] == []


def test_parse_sync_batch_response_missing_beat_index_omitted_not_fatal():
    """A beat the model forgot to include must not crash the whole batch -
    it's simply absent from the returned dict (caller treats that as zero
    candidates for that one beat, not an error for the others)."""
    raw = json.dumps({"results": [
        {"beat_index": 1, "candidates": [{"start": 1.0, "end": 2.0, "confidence": 0.8, "reason": "x"}]},
        # beat_index 2 is missing entirely
        {"beat_index": 3, "candidates": [{"start": 5.0, "end": 6.0, "confidence": 0.6, "reason": "y"}]},
    ]})
    result = _parse_sync_batch_response(raw)
    assert set(result.keys()) == {1, 3}
    assert 2 not in result


def test_parse_sync_batch_response_strips_markdown_fence():
    raw = "```json\n" + json.dumps({"results": []}) + "\n```"
    assert _parse_sync_batch_response(raw) == {}


def test_parse_sync_batch_response_rejects_missing_results_key():
    try:
        _parse_sync_batch_response(json.dumps({"beats": []}))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_rejects_results_not_a_list():
    try:
        _parse_sync_batch_response(json.dumps({"results": "none"}))
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_rejects_entry_missing_beat_index():
    raw = json.dumps({"results": [{"candidates": []}]})
    try:
        _parse_sync_batch_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_rejects_entry_missing_candidates():
    raw = json.dumps({"results": [{"beat_index": 1}]})
    try:
        _parse_sync_batch_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_rejects_non_integer_beat_index():
    raw = json.dumps({"results": [{"beat_index": "one", "candidates": []}]})
    try:
        _parse_sync_batch_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_rejects_malformed_candidate():
    raw = json.dumps({"results": [
        {"beat_index": 1, "candidates": [{"start": 10.0, "end": 5.0, "confidence": 0.5, "reason": "x"}]},
    ]})
    try:
        _parse_sync_batch_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_rejects_confidence_out_of_range():
    raw = json.dumps({"results": [
        {"beat_index": 1, "candidates": [{"start": 1.0, "end": 2.0, "confidence": 1.5, "reason": "x"}]},
    ]})
    try:
        _parse_sync_batch_response(raw)
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


def test_parse_sync_batch_response_invalid_json_rejected():
    try:
        _parse_sync_batch_response("not json at all {{{")
        assert False, "expected AIProviderError"
    except AIProviderError:
        pass


# --- provider integration (mocked HTTP via patched _chat_completion) ---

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


def test_synchronize_beats_batch_sends_all_beats_in_one_call():
    """The core request-count fix: N beats must produce exactly ONE
    _chat_completion call, with all N beats present in the prompt."""
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    call_count = 0
    captured = {}

    def fake_chat_completion(self, payload):
        nonlocal call_count
        call_count += 1
        captured.update(payload)
        return json.dumps({"results": [
            {"beat_index": 1, "candidates": [{"start": 5.0, "end": 8.0, "confidence": 0.8, "reason": "matches"}]},
            {"beat_index": 2, "candidates": [{"start": 20.0, "end": 22.0, "confidence": 0.3, "reason": "weak guess"}]},
        ]})

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)

    beats = [
        Beat(beat_index=1, narration="Mara approaches the lighthouse."),
        Beat(beat_index=2, narration="Bram is trapped."),
    ]
    context = SourceContext(
        source_id="source_001", source_name="The Last Lighthouse",
        subtitle_context="[5.0s] Mara approaches the lighthouse.\n[20.0s] Bram is trapped.",
        transcript_excerpt="EXT. HARBOUR - DAY\nMara kneels beside the boat.",
    )
    results = provider.synchronize_beats_batch(beats, context)

    assert call_count == 1  # exactly one request for both beats
    assert len(results) == 2
    assert results[1][0].start == 5.0
    assert results[2][0].confidence == 0.3

    user_message = captured["messages"][1]["content"]
    assert "1. Mara approaches the lighthouse." in user_message
    assert "2. Bram is trapped." in user_message
    assert "source_001" in user_message
    assert "EXT. HARBOUR - DAY" in user_message


def test_synchronize_beats_batch_without_transcript():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    captured = {}

    def fake_chat_completion(self, payload):
        captured.update(payload)
        return json.dumps({"results": [{"beat_index": 1, "candidates": []}]})

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)

    beats = [Beat(beat_index=1, narration="A moment with no transcript available.")]
    context = SourceContext(source_id="source_001", source_name="X", subtitle_context="[1.0s] hi")
    results = provider.synchronize_beats_batch(beats, context)
    assert results == {1: []}
    assert "TRANSCRIPT EXCERPT" not in captured["messages"][1]["content"]


def test_synchronize_beats_batch_empty_beats_list_makes_no_call():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    call_count = 0

    def fake_chat_completion(self, payload):
        nonlocal call_count
        call_count += 1
        return json.dumps({"results": []})

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)
    context = SourceContext(source_id="source_001", source_name="X", subtitle_context="")
    results = provider.synchronize_beats_batch([], context)
    assert results == {}
    assert call_count == 0  # no point calling the API for zero beats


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


def _capture_system_prompt(max_candidates=None):
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    captured = {}

    def fake_chat_completion(self, payload):
        captured.update(payload)
        return json.dumps({"results": [{"beat_index": 1, "candidates": []}]})

    provider._chat_completion = fake_chat_completion.__get__(provider, OpenAICompatibleProvider)
    beats = [Beat(beat_index=1, narration="x")]
    context = SourceContext(source_id="source_001", source_name="X", subtitle_context="[1.0s] hi")
    if max_candidates is None:
        provider.synchronize_beats_batch(beats, context)
    else:
        provider.synchronize_beats_batch(beats, context, max_candidates_per_beat=max_candidates)
    return captured["messages"][0]["content"]


def test_system_prompt_tells_model_how_many_candidates_to_return():
    prompt = _capture_system_prompt(5)
    assert "up to 5 candidates per beat" in prompt
    assert "__MAX_CANDIDATES__" not in prompt


def test_system_prompt_defaults_to_three_candidates():
    assert "up to 3 candidates per beat" in _capture_system_prompt()


def test_system_prompt_tells_model_not_to_overlap_footage():
    prompt = _capture_system_prompt()
    assert "DISTINCT FOOTAGE" in prompt
    assert "must overlap" not in prompt  # sanity: the rule is a prohibition
    assert "no two candidates may overlap" in prompt
    assert "different beats" in prompt


def test_synchronize_beats_batch_rejects_zero_max_candidates():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    try:
        provider.synchronize_beats_batch(
            [Beat(beat_index=1, narration="x")],
            SourceContext(source_id="s", source_name="S", subtitle_context=""),
            max_candidates_per_beat=0,
        )
        assert False, "expected ValueError"
    except ValueError:
        pass
