"""
EmbeddingProvider - the interface every embedding backend sits behind
(docs/ARCHITECTURE.md: "local embedding model, API embedding,
future model" all behind an interface). Mirrors app/ai/provider.py's
pattern deliberately, for the same AGENTS.md reason: no feature calls a
specific vendor/model directly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProviderError(RuntimeError):
    """Raised on any embedding call failure. Never swallowed - a failed
    embed must surface, not silently produce a zero vector that would
    then silently rank everything as equally (ir)relevant."""


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, same order, same
        length. Raises EmbeddingProviderError on failure. All vectors
        from one provider/model must be the same dimensionality - callers
        (app/embeddings/store.py) rely on this."""
        raise NotImplementedError
