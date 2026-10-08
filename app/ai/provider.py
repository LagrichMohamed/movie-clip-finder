"""
AIProvider - the single interface every AI-backed feature calls through
(docs/ARCHITECTURE.md). Per AGENTS.md: no feature should call a specific
vendor's API directly.

Two operations:

- create_beats(narration): split raw narration text into an ordered list
  of beat strings.

- synchronize_beats_batch(beats, source_context): given ALL the beats
  being synced in this run and the textual context for ONE source, return
  every beat's candidate timestamp ranges in a SINGLE request. This is a
  deliberate cost/rate-limit optimization: a project with N beats and M
  sources previously made N*M requests (one per beat per source); this
  makes just M requests (one per source, covering every beat at once),
  since free-tier API quotas are request-count-limited, not primarily
  token-limited, and a feature-length movie's full subtitle track still
  comfortably fits in a single modern context window.

Both raise AIProviderError on failure or malformed output - never a
silent guess at the JSON level. Per explicit product decision: the
*model* itself is instructed to always offer its best-effort guess for
every beat (even a low-confidence one) rather than returning nothing -
see the system prompt in app/ai/openai_compatible.py. A provider
returning a genuinely empty candidate list for a beat is now the
exception (empty/unusable context), not the norm; it is still accepted
as valid (never treated as an error), it's just no longer the
recommended behavior.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class AIProviderError(RuntimeError):
    """Raised when a provider call fails or returns something unusable
    (network failure, malformed/invalid JSON, missing required fields).
    Never swallowed silently by the provider itself - see
    app/sync/engine.py for how callers turn this into a recorded 'error'
    sync status rather than crashing the whole run."""


@dataclass(frozen=True)
class Beat:
    """A single narration beat. Deliberately minimal - just enough for
    synchronize_beats_batch's prompt. Not the same object as
    app.database.db.NarrationBeatRecord (which also carries a DB row id);
    callers translate between them at the boundary."""
    beat_index: int
    narration: str


@dataclass(frozen=True)
class SourceContext:
    """The textual context for ONE source, for ONE synchronize_beats_batch
    call. subtitle_context is the source's full subtitle track (every
    entry, timestamped) - not a prefiltered subset - since batching all
    beats into one request means there's no per-beat context budget to
    protect; sending everything lets the model reason with full
    information."""
    source_id: str
    source_name: str
    subtitle_context: str
    transcript_excerpt: str | None = None


@dataclass(frozen=True)
class SyncCandidate:
    """One candidate timestamp range returned by synchronize_beats_batch.
    status is filled in by the caller (app/sync/engine.py's
    classify_confidence), never by the provider - a provider only reports
    what it found and how confident it is; deciding what counts as
    "matched" vs "low_confidence" is a project-level policy."""
    start: float
    end: float
    confidence: float
    reason: str
    status: str = "pending"


class AIProvider(ABC):
    @abstractmethod
    def create_beats(self, narration: str) -> list[str]:
        """Split raw English narration into an ordered list of beat
        strings (one visual/narrative unit each - a single sentence may
        become more than one beat if it describes more than one distinct
        event). Raises AIProviderError on failure or if the provider
        returns something that isn't a non-empty list of non-empty
        strings."""
        raise NotImplementedError

    @abstractmethod
    def synchronize_beats_batch(
        self, beats: list[Beat], source_context: SourceContext,
        max_candidates_per_beat: int = 3,
    ) -> dict[int, list[SyncCandidate]]:
        """Given ALL beats being synced this run and the textual context
        for ONE source, return every beat's candidates in a single
        request: {beat_index: [candidates]}. At most max_candidates_per_beat
        per beat, and no two candidates (same beat or different beats) may
        overlap in time - callers enforce this regardless
        (app/sync/overlap.py), but providers are told to avoid it up front. A beat_index the model
        omitted from its response is the caller's responsibility to
        default to an empty list for - this method itself only raises
        AIProviderError for a genuinely malformed/unusable response
        (invalid JSON, wrong shape, invalid field types), never for an
        incomplete-but-otherwise-valid one."""
        raise NotImplementedError
