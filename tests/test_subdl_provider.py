import io
import json
import zipfile
import tempfile
from pathlib import Path

from app.subtitles.provider import SubtitleProviderError, SubtitleSearchQuery, SubtitleSearchResult
from app.subtitles.subdl_provider import SubDLProvider

# Response shape taken verbatim from https://subdl.com/api-doc's documented example.
SAMPLE_RESPONSE = {
    "status": True,
    "results": [
        {
            "imdb_id": "tt1375666",
            "tmdb_id": 27205,
            "type": "movie",
            "name": "Inception",
            "sd_id": 123456,
            "first_air_date": None,
            "year": 2010,
        }
    ],
    "subtitles": [
        {
            "release_name": "Inception.2010.1080p.BluRay.x264",
            "name": "Inception.srt",
            "url": "/subtitle/3197651-3213944.zip",
            "season": None,
            "episode": None,
            "framerate": 0,
            "fps": "23.976",
            "language": "EN",
            "full_season": False,
        }
    ],
}

SAMPLE_ERROR_RESPONSE = {"status": False, "error": "No results found"}


def _zip_bytes_with_srt(filename="movie.srt", content=b"1\n00:00:01,000 --> 00:00:02,000\nHello\n"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(filename, content)
    return buf.getvalue()


def test_query_requires_at_least_one_identifier():
    try:
        SubtitleSearchQuery()
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_query_accepts_film_name_alone():
    q = SubtitleSearchQuery(film_name="Inception")
    assert q.film_name == "Inception"
    assert q.languages == ["EN"]


def test_search_requires_api_key_env(monkeypatch_env=None):
    import os
    saved = os.environ.pop("DEFINITELY_NOT_SET_SUBDL_KEY_XYZ", None)
    provider = SubDLProvider(api_key_env="DEFINITELY_NOT_SET_SUBDL_KEY_XYZ")
    try:
        provider._api_key()
        assert False, "expected SubtitleProviderError"
    except SubtitleProviderError:
        pass
    finally:
        if saved is not None:
            os.environ["DEFINITELY_NOT_SET_SUBDL_KEY_XYZ"] = saved


def test_search_parses_documented_response_shape():
    import os
    os.environ["TEST_SUBDL_KEY"] = "fake-key-for-test"
    provider = SubDLProvider(api_key_env="TEST_SUBDL_KEY")
    provider._get_json = lambda url: SAMPLE_RESPONSE

    results = provider.search(SubtitleSearchQuery(film_name="Inception"))

    assert len(results) == 1
    r = results[0]
    assert r.provider == "subdl"
    assert r.release_name == "Inception.2010.1080p.BluRay.x264"
    assert r.download_ref == "/subtitle/3197651-3213944.zip"
    assert r.fps == 23.976
    assert r.language == "EN"
    del os.environ["TEST_SUBDL_KEY"]


def test_search_raises_on_error_status():
    import os
    os.environ["TEST_SUBDL_KEY"] = "fake-key-for-test"
    provider = SubDLProvider(api_key_env="TEST_SUBDL_KEY")
    provider._get_json = lambda url: SAMPLE_ERROR_RESPONSE

    try:
        provider.search(SubtitleSearchQuery(film_name="Nonexistent Movie Title Xyz"))
        assert False, "expected SubtitleProviderError"
    except SubtitleProviderError as e:
        assert "No results found" in str(e)
    del os.environ["TEST_SUBDL_KEY"]


def test_search_handles_null_fps_gracefully():
    import os
    os.environ["TEST_SUBDL_KEY"] = "fake-key-for-test"
    provider = SubDLProvider(api_key_env="TEST_SUBDL_KEY")
    response = json.loads(json.dumps(SAMPLE_RESPONSE))  # deep copy
    response["subtitles"][0]["fps"] = None
    provider._get_json = lambda url: response

    results = provider.search(SubtitleSearchQuery(film_name="Inception"))
    assert results[0].fps is None
    del os.environ["TEST_SUBDL_KEY"]


def test_download_extracts_srt_from_zip():
    import os
    os.environ["TEST_SUBDL_KEY"] = "fake-key-for-test"
    provider = SubDLProvider(api_key_env="TEST_SUBDL_KEY")

    zip_content = _zip_bytes_with_srt()

    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return zip_content

    provider._urlopen_for_test = None  # marker, unused - just documenting intent

    import app.subtitles.subdl_provider as mod
    original_urlopen = mod.urllib.request.urlopen
    mod.urllib.request.urlopen = lambda req, timeout=None: FakeResponse()

    try:
        result = SubtitleSearchResult(
            provider="subdl", release_name="x", name="x.zip",
            download_ref="/subtitle/123-456.zip", language="EN",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = provider.download(result, tmp)
            assert path.exists()
            assert path.suffix == ".srt"
            assert path.read_bytes() == b"1\n00:00:01,000 --> 00:00:02,000\nHello\n"
    finally:
        mod.urllib.request.urlopen = original_urlopen
        del os.environ["TEST_SUBDL_KEY"]


def test_download_rejects_non_zip_content():
    import os
    os.environ["TEST_SUBDL_KEY"] = "fake-key-for-test"
    provider = SubDLProvider(api_key_env="TEST_SUBDL_KEY")

    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"not a zip file"

    import app.subtitles.subdl_provider as mod
    original_urlopen = mod.urllib.request.urlopen
    mod.urllib.request.urlopen = lambda req, timeout=None: FakeResponse()

    try:
        result = SubtitleSearchResult(
            provider="subdl", release_name="x", name="x.zip",
            download_ref="/subtitle/123-456.zip", language="EN",
        )
        with tempfile.TemporaryDirectory() as tmp:
            try:
                provider.download(result, tmp)
                assert False, "expected SubtitleProviderError"
            except SubtitleProviderError:
                pass
    finally:
        mod.urllib.request.urlopen = original_urlopen
        del os.environ["TEST_SUBDL_KEY"]


def test_download_rejects_wrong_provider_result():
    import os
    os.environ["TEST_SUBDL_KEY"] = "fake-key-for-test"
    provider = SubDLProvider(api_key_env="TEST_SUBDL_KEY")
    result = SubtitleSearchResult(
        provider="local", release_name="x", name="x.srt", download_ref="/x", language="EN"
    )
    try:
        provider.download(result, "/tmp")
        assert False, "expected SubtitleProviderError"
    except SubtitleProviderError:
        pass
    del os.environ["TEST_SUBDL_KEY"]
