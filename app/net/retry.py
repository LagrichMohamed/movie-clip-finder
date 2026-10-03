"""
Shared HTTP helpers for free-tier API providers.

Free API tiers are defined by rate limits, so hitting HTTP 429 ("slow
down") is a normal event, not a failure: this module retries 429/503 with
exponential backoff (honoring a numeric Retry-After header when the
server sends one) before giving up. Connection failures (server down,
DNS, refused) are NOT retried - those fail fast, so a dead endpoint
doesn't stall a run (see the circuit breaker in
app/search/candidate_search.py).

Also provides describe_http_error(), which includes the start of the
response body in error messages. Providers usually explain exactly what's
wrong there ("API key not valid", "quota exceeded for this model"), which
is far more useful than a bare "HTTP Error 400".

`urlopen` is resolved at call time (not bound as a default argument) so
tests that monkeypatch urllib.request.urlopen keep working.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request

RETRYABLE_STATUS_CODES = (429, 503)
MAX_BACKOFF_SECONDS = 60.0


def _retry_after_seconds(error: urllib.error.HTTPError) -> float | None:
    value = error.headers.get("Retry-After") if error.headers else None
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None   # HTTP-date form of Retry-After: ignore, use backoff instead
    return seconds if seconds >= 0 else None


def urlopen_with_retry(
    request: urllib.request.Request,
    *,
    timeout: float,
    max_retries: int = 3,
    base_delay: float = 2.0,
    sleep=None,
    urlopen=None,
):
    """Like urllib.request.urlopen, but retries HTTP 429/503 up to
    max_retries times with exponential backoff (base_delay * 2**attempt,
    capped at MAX_BACKOFF_SECONDS, or the server's Retry-After if given).
    Any other error - including a 429/503 that persists past the retry
    budget - propagates unchanged for the caller to wrap."""
    sleep = sleep or time.sleep
    opener = urlopen or urllib.request.urlopen

    attempt = 0
    while True:
        try:
            return opener(request, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                delay = _retry_after_seconds(e)
                if delay is None:
                    delay = base_delay * (2 ** attempt)
                sleep(min(delay, MAX_BACKOFF_SECONDS))
                attempt += 1
                continue
            raise


def describe_http_error(error: urllib.error.HTTPError, *, max_body_chars: int = 300) -> str:
    """'HTTP 429 Too Many Requests: <start of response body>' - never
    includes request headers or the URL, so it can't leak an API key."""
    body = ""
    try:
        raw = error.read()
        body = raw.decode("utf-8", errors="replace").strip()
    except Exception:
        body = ""
    if len(body) > max_body_chars:
        body = body[:max_body_chars] + "..."
    detail = f": {body}" if body else ""
    return f"HTTP {error.code} {error.reason}{detail}"
