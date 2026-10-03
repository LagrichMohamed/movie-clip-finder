"""
SubDL subtitle provider.

Implemented against SubDL's published API docs at https://subdl.com/api-doc
(fetched fresh, not from training memory - that page can change; if
requests start failing with an unexpected response shape, re-check it
before assuming this code is broken).

Endpoint: GET https://api.subdl.com/api/v1/subtitles
    params: api_key (required), plus at least one of film_name/file_name/
    sd_id/imdb_id/tmdb_id, optionally type/season_number/episode_number/
    year/languages/subs_per_page/...
Response: {"status": bool, "results": [...], "subtitles": [...], "error"?: str}
Download: https://dl.subdl.com + subtitles[].url -> a .zip containing the
    actual .srt/.sub/.ass file(s).

Free API keys: 2,000 requests/day. Anonymous downloads: 300/day per IP;
passing the API key on download (query param or x-api-key header) uses
the account's paid download quota instead - harmless to include even on
a free key, so it's sent whenever available.

This has been exercised against the documented schema and with mocked
HTTP responses in tests/test_subdl_provider.py, but NOT against the live
network from this environment (no internet access here). Test it against
a real API key before relying on it.
"""
from __future__ import annotations

import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from app.net.retry import describe_http_error, urlopen_with_retry
from app.subtitles.provider import (
    SubtitleProvider,
    SubtitleProviderError,
    SubtitleSearchQuery,
    SubtitleSearchResult,
)

SEARCH_URL = "https://api.subdl.com/api/v1/subtitles"
DOWNLOAD_HOST = "https://dl.subdl.com"

_SUBTITLE_EXTENSIONS = (".srt", ".vtt", ".ass")


class SubDLProvider(SubtitleProvider):
    def __init__(self, *, api_key_env: str = "SUBDL_API_KEY", timeout: float = 30.0):
        self.api_key_env = api_key_env
        self.timeout = timeout

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise SubtitleProviderError(
                f"Environment variable {self.api_key_env!r} is not set. "
                f"Get a free API key at https://subdl.com/panel/api and set it "
                f"before running (see SETUP.md)."
            )
        return key

    def search(self, query: SubtitleSearchQuery) -> list[SubtitleSearchResult]:
        params: dict[str, str] = {"api_key": self._api_key()}
        if query.film_name:
            params["film_name"] = query.film_name
        if query.file_name:
            params["file_name"] = query.file_name
        if query.sd_id:
            params["sd_id"] = query.sd_id
        if query.imdb_id:
            params["imdb_id"] = query.imdb_id
        if query.tmdb_id:
            params["tmdb_id"] = query.tmdb_id
        if query.media_type:
            params["type"] = query.media_type
        if query.season_number is not None:
            params["season_number"] = str(query.season_number)
        if query.episode_number is not None:
            params["episode_number"] = str(query.episode_number)
        if query.year is not None:
            params["year"] = str(query.year)
        if query.languages:
            params["languages"] = ",".join(query.languages)

        url = f"{SEARCH_URL}?{urllib.parse.urlencode(params)}"
        data = self._get_json(url)

        if not data.get("status"):
            raise SubtitleProviderError(
                f"SubDL search failed: {data.get('error', 'unknown error')}"
            )

        results = []
        for s in data.get("subtitles", []):
            fps = None
            if s.get("fps") not in (None, "", "null"):
                try:
                    fps = float(s["fps"])
                except (TypeError, ValueError):
                    fps = None

            results.append(
                SubtitleSearchResult(
                    provider="subdl",
                    release_name=s.get("release_name", ""),
                    name=s.get("name", ""),
                    download_ref=s.get("url", ""),
                    language=s.get("language") or s.get("lang") or "",
                    fps=fps,
                    season=s.get("season"),
                    episode=s.get("episode"),
                    full_season=bool(s.get("full_season", False)),
                )
            )
        return results

    def download(self, result: SubtitleSearchResult, dest_dir: str | Path) -> Path:
        if result.provider != "subdl":
            raise SubtitleProviderError(
                f"SubDLProvider.download() got a result from provider={result.provider!r}"
            )
        if not result.download_ref:
            raise SubtitleProviderError("Search result has no download_ref (empty 'url')")

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        url = DOWNLOAD_HOST + result.download_ref
        api_key = os.environ.get(self.api_key_env)
        headers = {"x-api-key": api_key} if api_key else {}

        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                content = resp.read()
        except urllib.error.URLError as e:
            raise SubtitleProviderError(f"Failed downloading {url}: {e}") from e

        try:
            zf = zipfile.ZipFile(io.BytesIO(content))
        except zipfile.BadZipFile as e:
            raise SubtitleProviderError(
                f"Downloaded file from {url} was not a valid zip: {e}"
            ) from e

        subtitle_names = [
            n for n in zf.namelist() if n.lower().endswith(_SUBTITLE_EXTENSIONS)
        ]
        if not subtitle_names:
            raise SubtitleProviderError(
                f"No .srt/.vtt/.ass file found inside the zip downloaded from {url}"
            )

        chosen = subtitle_names[0]
        dest_path = dest_dir / Path(chosen).name
        with zf.open(chosen) as src, open(dest_path, "wb") as out:
            out.write(src.read())

        return dest_path

    def _get_json(self, url: str) -> dict:
        # SubDL requires the API key as a query parameter, so the raw URL
        # contains a secret - never put it in an error message or log line.
        safe_url = _redact_api_key(url)
        try:
            request = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urlopen_with_retry(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise SubtitleProviderError(f"Request to {safe_url} failed: {describe_http_error(e)}") from e
        except urllib.error.URLError as e:
            raise SubtitleProviderError(f"Request to {safe_url} failed: {_redact_api_key(str(e))}") from e
        except json.JSONDecodeError as e:
            raise SubtitleProviderError(f"Response from {safe_url} was not valid JSON: {e}") from e


def _redact_api_key(text: str) -> str:
    """Replace the value of any api_key=... query parameter with ***."""
    return re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", text)
