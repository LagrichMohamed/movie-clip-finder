import json

from app.embeddings.openai_compatible import OpenAICompatibleEmbeddingProvider
from app.embeddings.provider import EmbeddingProviderError


def test_embed_empty_list_returns_empty():
    provider = OpenAICompatibleEmbeddingProvider(base_url="http://localhost:11434/v1", model="fake-model")
    assert provider.embed([]) == []


def test_api_key_env_missing_raises():
    import os
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://localhost:11434/v1", model="fake-model",
        api_key_env="DEFINITELY_NOT_SET_EMBED_KEY_XYZ",
    )
    os.environ.pop("DEFINITELY_NOT_SET_EMBED_KEY_XYZ", None)
    try:
        provider._api_key()
        assert False, "expected EmbeddingProviderError"
    except EmbeddingProviderError:
        pass


def test_api_key_env_none_returns_none():
    provider = OpenAICompatibleEmbeddingProvider(base_url="http://localhost:11434/v1", model="fake-model")
    assert provider._api_key() is None


def test_embed_parses_openai_shaped_response():
    provider = OpenAICompatibleEmbeddingProvider(base_url="http://localhost:11434/v1", model="fake-model")

    captured_payload = {}

    def fake_embed_batch(self, texts):
        captured_payload["texts"] = texts
        return [[0.1, 0.2, 0.3] for _ in texts]

    provider._embed_batch = fake_embed_batch.__get__(provider, OpenAICompatibleEmbeddingProvider)

    vectors = provider.embed(["hello", "world"])
    assert vectors == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert captured_payload["texts"] == ["hello", "world"]


def test_embed_respects_batch_size():
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://localhost:11434/v1", model="fake-model", batch_size=2
    )

    calls = []

    def fake_embed_batch(self, texts):
        calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    provider._embed_batch = fake_embed_batch.__get__(provider, OpenAICompatibleEmbeddingProvider)

    texts = ["a", "bb", "ccc", "dddd", "e"]
    vectors = provider.embed(texts)
    assert len(vectors) == 5
    assert len(calls) == 3  # batches of 2, 2, 1
    assert calls[0] == ["a", "bb"]
    assert calls[1] == ["ccc", "dddd"]
    assert calls[2] == ["e"]


def test_embed_batch_orders_by_response_index():
    # Simulate a provider that returns embeddings out of order - the code
    # must sort by the "index" field rather than trust response ordering.
    provider = OpenAICompatibleEmbeddingProvider(base_url="http://localhost:11434/v1", model="fake-model")

    import app.embeddings.openai_compatible as mod

    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            body = {
                "data": [
                    {"embedding": [9.0], "index": 1},
                    {"embedding": [1.0], "index": 0},
                ]
            }
            return json.dumps(body).encode("utf-8")

    original_urlopen = mod.urllib.request.urlopen
    mod.urllib.request.urlopen = lambda req, timeout=None: FakeResponse()
    try:
        vectors = provider._embed_batch(["first", "second"])
        assert vectors == [[1.0], [9.0]]
    finally:
        mod.urllib.request.urlopen = original_urlopen


def test_embed_batch_raises_on_unexpected_shape():
    provider = OpenAICompatibleEmbeddingProvider(base_url="http://localhost:11434/v1", model="fake-model")
    import app.embeddings.openai_compatible as mod

    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"unexpected": "shape"}).encode("utf-8")

    original_urlopen = mod.urllib.request.urlopen
    mod.urllib.request.urlopen = lambda req, timeout=None: FakeResponse()
    try:
        try:
            provider._embed_batch(["x"])
            assert False, "expected EmbeddingProviderError"
        except EmbeddingProviderError:
            pass
    finally:
        mod.urllib.request.urlopen = original_urlopen
