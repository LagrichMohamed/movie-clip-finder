"""
SubtitleProvider — the interface every subtitle source sits behind
(docs/ARCHITECTURE.md). Do not call SubDL, OpenSubtitles, or any
other vendor directly from CLI/business logic - go through this.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


class SubtitleProviderError(RuntimeError):
    """Raised on any provider failure (network, auth, no results, bad
    download). Never swallowed - a failed subtitle fetch must surface,
    not silently fall through to an empty/wrong subtitle file."""


@dataclass(frozen=True)
class SubtitleSearchQuery:
    film_name: str | None = None
    file_name: str | None = None
    imdb_id: str | None = None
    tmdb_id: str | None = None
    sd_id: str | None = None
    media_type: str | None = None   # "movie" | "tv"
    season_number: int | None = None
    episode_number: int | None = None
    year: int | None = None
    languages: list[str] = field(default_factory=lambda: ["EN"])

    def __post_init__(self):
        if not any([self.film_name, self.file_name, self.imdb_id, self.tmdb_id, self.sd_id]):
            raise ValueError(
                "At least one of film_name/file_name/imdb_id/tmdb_id/sd_id is required"
            )


@dataclass(frozen=True)
class SubtitleSearchResult:
    provider: str
    release_name: str
    name: str
    download_ref: str          # provider-specific reference passed back into download()
    language: str
    fps: float | None = None
    season: int | None = None
    episode: int | None = None
    full_season: bool = False


class SubtitleProvider(ABC):
    @abstractmethod
    def search(self, query: SubtitleSearchQuery) -> list[SubtitleSearchResult]:
        """Return candidate subtitles for the query, most relevant first
        where the provider supports ranking. Never returns a guess when
        nothing matches - returns an empty list instead."""
        raise NotImplementedError

    @abstractmethod
    def download(self, result: SubtitleSearchResult, dest_dir: str | Path) -> Path:
        """Fetch the chosen result's subtitle file into dest_dir and
        return the path to the (single) subtitle file. Raises
        SubtitleProviderError on any failure."""
        raise NotImplementedError
