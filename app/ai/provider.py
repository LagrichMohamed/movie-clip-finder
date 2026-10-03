"""
AIProvider - the single interface every AI-backed feature calls through
(docs/ARCHITECTURE.md). Per AGENTS.md: no feature should call a specific
vendor's API directly.

Two operations, matching the redesign:

- create_beats(narration): split raw narration text into an ordered list
  of beat strings. Simpler than the old design's per-beat
  visual_requirements extraction - since synchronize_beat (not local
  keyword matching) is now the authoritative retrieval mechanism, the AI
  doesn't need to separately hand back structured keywords; any local
  prefiltering derives its own keywords straight from the beat text (see
  app/sync/engine.py).

- synchronize_beat(beat, source_context): given one narration beat and
  the textual context for ONE source (subtitle context window(s) with
  real timestamps, plus an optional transcript excerpt), return candidate
  timestamp ranges with confidence + reason. This is the core of the
  redesign - the AI decides where a beat occurs in a source, not local
  FTS/embedding scoring.

Both raise AIProviderError on failure or malformed output - never a
silent guess. A provider returning zero candidates for a beat it
genuinely couldn't match is a valid, honest outcome (not an error); a
provider returning unparseable JSON, or JSON missing required fields, IS
an error and must be reported as one (see app/sync/engine.py's status
handling - "error" is a distinct state from "unmatched").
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
    synchronize_beat's prompt. Not the same object as
    app.database.db.NarrationBeatRecord (which also carries a DB row id);
    callers translate between them at the boundary."""
    beat_index: int
    narration: str


@dataclass(frozen=True)
class SourceContext:
    """The textual context for ONE source, for ONE synchronize_beat call.
    subtitle_context is pre-built text (see app/sync/context.py /
    app/sync/engine.py) - typically the local keyword prefilter's
    matching context window(s), not the entire source's subtitle track."""
    source_id: str
    source_name: str
    subtitle_context: str
    transcript_excerpt: str | None = None


@dataclass(frozen=True)
class SyncCandidate:
    """One candidate timestamp range returned by synchronize_beat. status
    is filled in by the caller (app/sync/engine.py's classify_confidence),
    never by the provider - a provider only reports what it found and how
    confident it is; deciding what counts as "matched" vs "low_confidence"
    is a project-level policy, not the provider's job."""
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
    def synchronize_beat(self, beat: Beat, source_context: SourceContext) -> list[SyncCandidate]:
        """Given one beat and the textual context for one source, return
        candidate timestamp ranges. An empty list is a valid, honest
        answer (no match found in the given context). Raises
        AIProviderError if the provider fails or returns malformed JSON -
        this must never be silently treated the same as 'no match'."""
        raise NotImplementedError
