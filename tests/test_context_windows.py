from dataclasses import dataclass

from app.sync.context import build_context_windows, ContextWindow


@dataclass
class FakeEntry:
    id: int
    start: float
    end: float
    text: str


def test_build_context_windows_empty_entries():
    assert build_context_windows([]) == []


def test_build_context_windows_basic_overlap():
    entries = [
        FakeEntry(1, 0.0, 2.0, "Hello"),
        FakeEntry(2, 8.0, 10.0, "There"),
    ]
    windows = build_context_windows(entries, window_seconds=12.0, overlap_seconds=6.0)
    # entry 2 (8.0-10.0) should appear in more than one window due to overlap
    windows_with_entry_2 = [w for w in windows if 2 in w.entry_ids]
    assert len(windows_with_entry_2) >= 2


def test_build_context_windows_skips_empty_spans():
    entries = [FakeEntry(1, 0.0, 2.0, "Start"), FakeEntry(2, 500.0, 502.0, "Much later")]
    windows = build_context_windows(entries, window_seconds=12.0, overlap_seconds=6.0)
    assert all(w.entry_ids for w in windows)  # no empty windows emitted


def test_build_context_windows_text_includes_timestamps():
    entries = [FakeEntry(1, 5.0, 7.0, "Some dialogue")]
    windows = build_context_windows(entries, window_seconds=12.0, overlap_seconds=6.0)
    assert len(windows) >= 1
    assert "[5.0s]" in windows[0].text
    assert "Some dialogue" in windows[0].text


def test_build_context_windows_indices_sequential():
    entries = [FakeEntry(1, 0.0, 2.0, "A"), FakeEntry(2, 20.0, 22.0, "B"), FakeEntry(3, 40.0, 42.0, "C")]
    windows = build_context_windows(entries, window_seconds=12.0, overlap_seconds=6.0)
    indices = [w.window_index for w in windows]
    assert indices == list(range(1, len(windows) + 1))


def test_build_context_windows_rejects_invalid_window_seconds():
    try:
        build_context_windows([FakeEntry(1, 0.0, 1.0, "x")], window_seconds=0)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_context_windows_rejects_overlap_larger_than_window():
    try:
        build_context_windows([FakeEntry(1, 0.0, 1.0, "x")], window_seconds=10, overlap_seconds=10)
        assert False, "expected ValueError"
    except ValueError:
        pass
    try:
        build_context_windows([FakeEntry(1, 0.0, 1.0, "x")], window_seconds=10, overlap_seconds=15)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_build_context_windows_zero_overlap_allowed():
    entries = [FakeEntry(1, 0.0, 2.0, "A"), FakeEntry(2, 15.0, 17.0, "B")]
    windows = build_context_windows(entries, window_seconds=12.0, overlap_seconds=0.0)
    assert len(windows) == 2  # no overlap -> each entry in exactly one window
    assert windows[0].entry_ids == [1]
    assert windows[1].entry_ids == [2]


def test_build_context_windows_multiple_entries_same_window():
    entries = [
        FakeEntry(1, 1.0, 2.0, "First"),
        FakeEntry(2, 3.0, 4.0, "Second"),
        FakeEntry(3, 5.0, 6.0, "Third"),
    ]
    windows = build_context_windows(entries, window_seconds=12.0, overlap_seconds=0.0)
    assert len(windows) == 1
    assert windows[0].entry_ids == [1, 2, 3]
    assert "First" in windows[0].text
    assert "Second" in windows[0].text
    assert "Third" in windows[0].text
