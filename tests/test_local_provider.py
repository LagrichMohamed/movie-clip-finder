import tempfile
from pathlib import Path

from app.subtitles.local_provider import LocalSubtitleProvider
from app.subtitles.provider import SubtitleProviderError, SubtitleSearchQuery, SubtitleSearchResult


def test_search_finds_matching_file_by_substring():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "The Last Lighthouse.en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n")
        (tmp_path / "Some Other Movie.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n")
        (tmp_path / "not_a_subtitle.txt").write_text("irrelevant")

        provider = LocalSubtitleProvider(tmp_path)
        results = provider.search(SubtitleSearchQuery(film_name="Last Lighthouse"))

        assert len(results) == 1
        assert results[0].provider == "local"
        assert "The Last Lighthouse" in results[0].name


def test_search_returns_all_when_no_term_given():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "a.srt").write_text("x")
        (tmp_path / "b.vtt").write_text("x")

        provider = LocalSubtitleProvider(tmp_path)
        # sd_id set so the query is valid even with no useful search term
        results = provider.search(SubtitleSearchQuery(sd_id="123"))
        assert len(results) == 2


def test_search_nonexistent_dir_returns_empty():
    provider = LocalSubtitleProvider("/definitely/does/not/exist/xyz")
    results = provider.search(SubtitleSearchQuery(film_name="anything"))
    assert results == []


def test_download_copies_file():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "subs"
        src_dir.mkdir()
        src_file = src_dir / "movie.srt"
        src_file.write_text("1\n00:00:01,000 --> 00:00:02,000\nHello\n")

        provider = LocalSubtitleProvider(src_dir)
        results = provider.search(SubtitleSearchQuery(sd_id="1"))
        assert len(results) == 1

        dest_dir = tmp_path / "downloaded"
        downloaded_path = provider.download(results[0], dest_dir)

        assert downloaded_path.exists()
        assert downloaded_path.read_text() == "1\n00:00:01,000 --> 00:00:02,000\nHello\n"
        # original untouched
        assert src_file.exists()


def test_download_missing_file_raises():
    provider = LocalSubtitleProvider("/tmp")
    fake_result = SubtitleSearchResult(
        provider="local", release_name="x", name="x.srt",
        download_ref="/does/not/exist.srt", language="unknown",
    )
    try:
        provider.download(fake_result, "/tmp/dest")
        assert False, "expected SubtitleProviderError"
    except SubtitleProviderError:
        pass


def test_download_rejects_wrong_provider_result():
    provider = LocalSubtitleProvider("/tmp")
    fake_result = SubtitleSearchResult(
        provider="subdl", release_name="x", name="x.zip", download_ref="/x", language="EN"
    )
    try:
        provider.download(fake_result, "/tmp/dest")
        assert False, "expected SubtitleProviderError"
    except SubtitleProviderError:
        pass
