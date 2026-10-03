"""
Generic OpenAI-compatible /embeddings adapter (docs/ARCHITECTURE.md). Same rationale as app/ai/openai_compatible.py: works against
a local Ollama server serving an embedding model (e.g. nomic-embed-text,
mxbai-embed-large) via its OpenAI-compatible endpoint, or any hosted
OpenAI-compatible API - one adapter, no vendor lock-in, no new
dependency (stdlib urllib only).

Response shape follows OpenAI's stable, well-documented /embeddings API:
    {"data": [{"embedding": [...], "index": 0}, ...], "model": "...", "usage": {...}}
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from app.embeddings.provider import EmbeddingProvider, EmbeddingProviderError
from app.net.retry import describe_http_error, urlopen_with_retry

# Most providers cap how many inputs one request can carry; batch to stay
# well under typical limits (OpenAI's is much higher, but local servers
# and other providers vary - safe default, not tuned to one vendor).
DEFAULT_BATCH_SIZE = 64


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout: float = 15.0,      # shorter than the AI provider's default: candidate_search.py
                                     # health-checks this provider once per batch, so a slow/hung
                                     # endpoint shouldn't be able to stall a run for a full minute
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.batch_size = batch_size

    def _api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise EmbeddingProviderError(
                f"Environment variable {self.api_key_env!r} is not set."
            )
        return key

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            all_vectors.extend(self._embed_batch(batch))

        if len(all_vectors) != len(texts):
            raise EmbeddingProviderError(
                f"Expected {len(texts)} embeddings back, got {len(all_vectors)}"
            )
        return all_vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        api_key = self._api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # A single text is sent as a plain string, exactly the shape Google's
        # Gemini OpenAI-compatibility docs show for /embeddings; multiple
        # texts use the array form from the OpenAI spec. If a provider ever
        # rejects arrays, --batch-size 1 forces the plain-string shape for
        # every request.
        payload_input = texts[0] if len(texts) == 1 else texts
        payload = {"model": self.model, "input": payload_input}
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urlopen_with_retry(request, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise EmbeddingProviderError(f"Request to {url} failed: {describe_http_error(e)}") from e
        except urllib.error.URLError as e:
            raise EmbeddingProviderError(f"Request to {url} failed: {e}") from e
        except json.JSONDecodeError as e:
            raise EmbeddingProviderError(f"Response from {url} was not valid JSON: {e}") from e

        try:
            data = body["data"]
            # data[].index tells us the original position; sort defensively
            # rather than assuming the provider preserves input order.
            ordered = sorted(data, key=lambda d: d.get("index", 0))
            return [d["embedding"] for d in ordered]
        except (KeyError, TypeError) as e:
            raise EmbeddingProviderError(
                f"Unexpected response shape from {url}: {body!r}"
            ) from e
