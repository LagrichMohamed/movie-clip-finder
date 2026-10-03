"""
LocalSubtitleProvider:

"The user should always be able to simply give the application movie.mkv
+ movie.en.srt and bypass external services entirely."

The CLI's `index --srt` flag already covers the common case directly
without going through this interface at all. This class exists so the
*interface* stays honest when someone builds a workflow generically over
SubtitleProvider (e.g. "try SubDL, fall back to a local folder") rather
than hardcoding one path - per AGENTS.md, every subtitle source sits
behind the same interface.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from app.subtitles.provider import (
    SubtitleProvider,
    SubtitleProviderError,
    SubtitleSearchQuery,
    SubtitleSearchResult,
)

_SUBTITLE_EXTENSIONS = (".srt", ".vtt", ".ass")


class LocalSubtitleProvider(SubtitleProvider):
    """Searches a local folder of pre-downloaded subtitle files by a
    simple case-insensitive filename substring match. No network calls."""

    def __init__(self, subtitle_dir: str | Path):
        self.subtitle_dir = Path(subtitle_dir)

    def search(self, query: SubtitleSearchQuery) -> list[SubtitleSearchResult]:
        if not self.subtitle_dir.exists():
            return []

        term = (query.film_name or query.file_name or "").lower().strip()
        results = []
        for f in sorted(self.subtitle_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in _SUBTITLE_EXTENSIONS:
                continue
            if term and term not in f.stem.lower():
                continue
            results.append(
                SubtitleSearchResult(
                    provider="local",
                    release_name=f.stem,
                    name=f.name,
                    download_ref=str(f.resolve()),
                    language="unknown",
                )
            )
        return results

    def download(self, result: SubtitleSearchResult, dest_dir: str | Path) -> Path:
        if result.provider != "local":
            raise SubtitleProviderError(
                f"LocalSubtitleProvider.download() got a result from provider={result.provider!r}"
            )

        src = Path(result.download_ref)
        if not src.exists():
            raise SubtitleProviderError(f"Local subtitle file not found: {src}")

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / src.name
        shutil.copyfile(src, dest_path)
        return dest_path
