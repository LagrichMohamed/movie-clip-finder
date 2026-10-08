"""
Generic OpenAI-compatible chat-completions adapter.

Works against anything speaking the OpenAI /chat/completions shape - a
free hosted API (Gemini's OpenAI-compatibility endpoint, Groq) or a local
Ollama server. Free hosted APIs are the default; local models are
supported through the same adapter but are secondary (see app/ai/presets.py).

Uses only the standard library (urllib) so the project keeps its
near-zero-runtime-dependency footprint. Never hardcodes an API key - it's
read from an environment variable whose *name* is passed in as config.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from app.ai.provider import AIProvider, AIProviderError, Beat, SourceContext, SyncCandidate
from app.net.retry import describe_http_error, urlopen_with_retry

_BEATS_SYSTEM_PROMPT = """You split English voiceover narration into visual beats for a movie clip-finding tool.

Rules:
- A beat is one distinct visual event. A single sentence can contain more than one beat if it describes more than one action (e.g. "He walks over and notices the wound" is two beats).
- Preserve script order.
- Do not summarize, translate, paraphrase, or add narration that isn't in the input - each beat should be a verbatim or near-verbatim slice of the input text.
- Respond with ONLY a JSON array of strings, no prose, no markdown fences, no extra fields. Example:
  ["Mara wakes up in the lighthouse.", "She looks out the window at the storm."]
"""

# Batched: ALL beats being synced this run are sent in ONE request per
# source, instead of one request per beat - a deliberate request-count
# optimization for rate-limited free tiers (see app/ai/provider.py).
_SYNC_BATCH_SYSTEM_PROMPT = """You are finding where narration beats are best represented in ONE video source, using its full subtitle track and (if given) its transcript.

You will be given:
- NARRATION BEATS: a numbered list of beats from a voiceover script. Each beat describes one moment/action.
- SUBTITLE CONTEXT: the FULL timestamped subtitle track for this source (format: [seconds] text). These timestamps are ground truth - always accurate.
- TRANSCRIPT EXCERPT (optional): screenplay/transcript text with NO timestamps. This is semantic evidence only - use it to understand what's happening, but derive every timestamp you return from the subtitle context, never from the transcript.

Task: for EVERY beat listed, identify the time range(s) in the subtitle context that best represent it.

IMPORTANT - always provide your best guess: for every beat, return AT LEAST ONE candidate, even if the match is weak or uncertain. If nothing in the subtitle context is a strong match, pick the closest/most plausible moment you can find and give it an honestly LOW confidence score (for example 0.1 to 0.3) rather than returning an empty list. Only return zero candidates for a beat if the subtitle context has truly no usable content at all (e.g. it is empty). A low-confidence guess the user can review is more useful than nothing.

Rules:
- Every "start"/"end" you return MUST come from (or be tightly bounded by) timestamps that actually appear in SUBTITLE CONTEXT. Never invent a timestamp not grounded in the given context.
- "confidence" is your own honest estimate from 0.0 to 1.0 of how well this range represents the beat. Be honest - a low score is expected and fine for a weak guess; just don't return nothing.
- "reason" is one short sentence explaining the match (or explaining why it's your best available guess, if weak).
- Return up to __MAX_CANDIDATES__ candidates per beat, best (highest confidence) first.
- DISTINCT FOOTAGE: no two candidates may overlap in time - not within the same beat, and not across different beats. The final video must never show the same footage twice. If two beats seem to match the same moment, give that moment to the beat it fits best, and give the other beat a DIFFERENT moment (its next best option). Candidate ranges for different beats must be separate stretches of the timeline.
- You MUST include one entry in "results" for EVERY beat_index you were given, in the same order, even if its candidates list ends up short.
- Respond with ONLY this JSON shape, no prose, no markdown fences:
  {"results": [{"beat_index": 1, "candidates": [{"start": <seconds>, "end": <seconds>, "confidence": <0-1>, "reason": "<short sentence>"}, ...]}, ...]}
"""


def _build_sync_batch_system_prompt(max_candidates: int) -> str:
    return _SYNC_BATCH_SYSTEM_PROMPT.replace("__MAX_CANDIDATES__", str(max_candidates))


class OpenAICompatibleProvider(AIProvider):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout

    def _api_key(self) -> str | None:
        if not self.api_key_env:
            return None  # e.g. a local Ollama server needs no key
        key = os.environ.get(self.api_key_env)
        if not key:
            raise AIProviderError(
                f"Environment variable {self.api_key_env!r} is not set. "
                f"Set it before running (see SETUP.md)."
            )
        return key

    def create_beats(self, narration: str) -> list[str]:
        if not narration.strip():
            raise AIProviderError("narration is empty")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _BEATS_SYSTEM_PROMPT},
                {"role": "user", "content": narration},
            ],
            "temperature": 0.0,
        }
        raw_text = self._chat_completion(payload)
        return _parse_beats_response(raw_text)

    def synchronize_beats_batch(
        self, beats: list[Beat], source_context: SourceContext,
        max_candidates_per_beat: int = 3,
    ) -> dict[int, list[SyncCandidate]]:
        if not beats:
            return {}
        if max_candidates_per_beat < 1:
            raise ValueError("max_candidates_per_beat must be >= 1")

        beats_block = "\n".join(f"{b.beat_index}. {b.narration}" for b in beats)
        user_content = f"NARRATION BEATS:\n{beats_block}\n\n"
        user_content += f"SOURCE: {source_context.source_name} ({source_context.source_id})\n\n"
        user_content += f"SUBTITLE CONTEXT:\n{source_context.subtitle_context or '(none available)'}\n"
        if source_context.transcript_excerpt:
            user_content += f"\nTRANSCRIPT EXCERPT:\n{source_context.transcript_excerpt}\n"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _build_sync_batch_system_prompt(max_candidates_per_beat)},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
        }
        raw_text = self._chat_completion(payload)
        return _parse_sync_batch_response(raw_text)

    def _chat_completion(self, payload: dict) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = self._api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urlopen_with_retry(request, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise AIProviderError(f"Request to {url} failed: {describe_http_error(e)}") from e
        except urllib.error.URLError as e:
            raise AIProviderError(f"Request to {url} failed: {e}") from e
        except json.JSONDecodeError as e:
            raise AIProviderError(f"Response from {url} was not valid JSON: {e}") from e

        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise AIProviderError(
                f"Unexpected response shape from {url}: {body!r}"
            ) from e


def _strip_markdown_fence(text: str) -> str:
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return match.group(1).strip() if match else text


def _parse_beats_response(raw_text: str) -> list[str]:
    """Parse the model's response into a list of beat strings. Tolerant
    of accidental markdown code fences; not tolerant of anything else - a
    malformed response is a hard failure, not a silent guess."""
    text = _strip_markdown_fence(raw_text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise AIProviderError(f"Model response was not valid JSON: {e}\nRaw: {raw_text!r}") from e

    if not isinstance(data, list) or not data:
        raise AIProviderError(f"Expected a non-empty JSON array of beat strings, got: {data!r}")
    if not all(isinstance(item, str) and item.strip() for item in data):
        raise AIProviderError(f"Every beat must be a non-empty string, got: {data!r}")

    return data


def _parse_candidate_dict(c: dict, *, context_label: str) -> SyncCandidate:
    """Shared per-candidate strict validation, used by the batch parser
    below. Malformed output must be rejected outright, not repaired or
    guessed at."""
    if not isinstance(c, dict):
        raise AIProviderError(f"{context_label} must be an object, got: {type(c).__name__}")
    for field in ("start", "end", "confidence", "reason"):
        if field not in c:
            raise AIProviderError(f"{context_label} missing required field {field!r}: {c!r}")

    start, end, confidence, reason = c["start"], c["end"], c["confidence"], c["reason"]
    if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
        raise AIProviderError(f"{context_label}.start/end must be numbers: {c!r}")
    if end <= start:
        raise AIProviderError(f"{context_label}.end must be > start: {c!r}")
    if not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0):
        raise AIProviderError(f"{context_label}.confidence must be a number in [0,1]: {c!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise AIProviderError(f"{context_label}.reason must be a non-empty string: {c!r}")

    return SyncCandidate(start=float(start), end=float(end), confidence=float(confidence), reason=reason.strip())


def _parse_sync_batch_response(raw_text: str) -> dict[int, list[SyncCandidate]]:
    """Parse and STRICTLY validate the model's synchronize_beats_batch
    response. Per docs/ARCHITECTURE.md: malformed AI output must be rejected
    outright, not repaired or guessed at - this raises AIProviderError
    for a structurally broken response (invalid JSON, wrong top-level
    shape, a malformed candidate). It is intentionally lenient about
    which beat_indices are PRESENT (a beat the model dropped from its
    response is left out of the returned dict rather than failing the
    whole batch - app/sync/engine.py treats a missing key as "zero
    candidates for that beat" so one omission doesn't cost every other
    beat in the same request its results)."""
    text = _strip_markdown_fence(raw_text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise AIProviderError(f"Model response was not valid JSON: {e}\nRaw: {raw_text!r}") from e

    if not isinstance(data, dict) or "results" not in data:
        raise AIProviderError(f"Expected {{'results': [...]}}, got: {data!r}")

    raw_results = data["results"]
    if not isinstance(raw_results, list):
        raise AIProviderError(f"'results' must be a list, got: {type(raw_results).__name__}")

    output: dict[int, list[SyncCandidate]] = {}
    for i, entry in enumerate(raw_results):
        if not isinstance(entry, dict):
            raise AIProviderError(f"results[{i}] must be an object, got: {type(entry).__name__}")
        if "beat_index" not in entry or "candidates" not in entry:
            raise AIProviderError(f"results[{i}] missing 'beat_index' or 'candidates': {entry!r}")

        beat_index = entry["beat_index"]
        if not isinstance(beat_index, int):
            raise AIProviderError(f"results[{i}].beat_index must be an integer: {entry!r}")

        raw_candidates = entry["candidates"]
        if not isinstance(raw_candidates, list):
            raise AIProviderError(f"results[{i}].candidates must be a list: {entry!r}")

        candidates = [
            _parse_candidate_dict(c, context_label=f"results[{i}].candidates[{j}]")
            for j, c in enumerate(raw_candidates)
        ]
        output[beat_index] = candidates

    return output
