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

_SYNC_SYSTEM_PROMPT = """You are finding where a narration beat is best represented in a video source, using the source's subtitle context and (if given) its transcript.

You will be given:
- NARRATION BEAT: one sentence/moment from a voiceover script.
- SUBTITLE CONTEXT: timestamped lines from the source's subtitles (format: [seconds] text). These timestamps are ground truth - always accurate.
- TRANSCRIPT EXCERPT (optional): screenplay/transcript text with NO timestamps. This is semantic evidence only - use it to understand what's happening, but derive every timestamp you return from the subtitle context, never from the transcript.

Task: identify which time range(s) in the subtitle context best correspond to the narration beat. You may return zero candidates if nothing in the given context matches - that is a valid, honest answer, better than guessing.

Rules:
- Every "start"/"end" you return MUST come from (or be tightly bounded by) timestamps that actually appear in SUBTITLE CONTEXT. Never invent a timestamp not grounded in the given context.
- "confidence" is your own honest estimate from 0.0 to 1.0 of how well this range represents the beat.
- "reason" is one short sentence explaining the match, referencing what you saw in the context.
- Return at most 3 candidates, best first.
- Respond with ONLY this JSON shape, no prose, no markdown fences:
  {"candidates": [{"start": <seconds>, "end": <seconds>, "confidence": <0-1>, "reason": "<short sentence>"}, ...]}
- If nothing matches: {"candidates": []}
"""


class OpenAICompatibleProvider(AIProvider):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout: float = 60.0,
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

    def synchronize_beat(self, beat: Beat, source_context: SourceContext) -> list[SyncCandidate]:
        user_content = f"NARRATION BEAT:\n{beat.narration}\n\n"
        user_content += f"SOURCE: {source_context.source_name} ({source_context.source_id})\n\n"
        user_content += f"SUBTITLE CONTEXT:\n{source_context.subtitle_context or '(none available)'}\n"
        if source_context.transcript_excerpt:
            user_content += f"\nTRANSCRIPT EXCERPT:\n{source_context.transcript_excerpt}\n"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYNC_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
        }
        raw_text = self._chat_completion(payload)
        return _parse_sync_response(raw_text)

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


def _parse_sync_response(raw_text: str) -> list[SyncCandidate]:
    """Parse and STRICTLY validate the model's synchronize_beat response.
    Per docs/ARCHITECTURE.md: malformed AI output must be rejected outright, not
    repaired or guessed at. A genuinely empty candidates list is valid
    (the model honestly found nothing); anything else wrong with the
    shape is an AIProviderError, which app/sync/engine.py records as a
    distinct 'error' status - never silently treated as 'no match'."""
    text = _strip_markdown_fence(raw_text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise AIProviderError(f"Model response was not valid JSON: {e}\nRaw: {raw_text!r}") from e

    if not isinstance(data, dict) or "candidates" not in data:
        raise AIProviderError(f"Expected {{'candidates': [...]}}, got: {data!r}")

    raw_candidates = data["candidates"]
    if not isinstance(raw_candidates, list):
        raise AIProviderError(f"'candidates' must be a list, got: {type(raw_candidates).__name__}")

    candidates = []
    for i, c in enumerate(raw_candidates):
        if not isinstance(c, dict):
            raise AIProviderError(f"candidates[{i}] must be an object, got: {type(c).__name__}")
        for field in ("start", "end", "confidence", "reason"):
            if field not in c:
                raise AIProviderError(f"candidates[{i}] missing required field {field!r}: {c!r}")

        start, end, confidence, reason = c["start"], c["end"], c["confidence"], c["reason"]
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise AIProviderError(f"candidates[{i}].start/end must be numbers: {c!r}")
        if end <= start:
            raise AIProviderError(f"candidates[{i}].end must be > start: {c!r}")
        if not isinstance(confidence, (int, float)) or not (0.0 <= confidence <= 1.0):
            raise AIProviderError(f"candidates[{i}].confidence must be a number in [0,1]: {c!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise AIProviderError(f"candidates[{i}].reason must be a non-empty string: {c!r}")

        candidates.append(SyncCandidate(
            start=float(start), end=float(end), confidence=float(confidence), reason=reason.strip(),
        ))

    return candidates
