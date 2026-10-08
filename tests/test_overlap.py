from app.ai.provider import SyncCandidate
from app.sync.overlap import resolve_overlaps


def c(start, end, confidence=0.8, reason="r"):
    return SyncCandidate(start=start, end=end, confidence=confidence, reason=reason)


def test_non_overlapping_candidates_all_kept_up_to_max():
    result = resolve_overlaps({1: [c(0, 5, 0.9), c(10, 15, 0.8), c(20, 25, 0.7), c(30, 35, 0.6)]}, max_per_beat=3)
    assert [(x.start, x.end) for x in result[1]] == [(0, 5), (10, 15), (20, 25)]


def test_overlap_between_beats_more_confident_beat_keeps_footage():
    per_beat = {
        1: [c(10, 15, 0.4), c(40, 45, 0.3)],   # weak guess overlapping beat 2's strong match
        2: [c(12, 18, 0.95)],
    }
    result = resolve_overlaps(per_beat, max_per_beat=1)
    assert (result[2][0].start, result[2][0].end) == (12, 18)     # strong match keeps it
    assert (result[1][0].start, result[1][0].end) == (40, 45)     # weak beat switches to its alternate


def test_tie_goes_to_earlier_beat_later_beat_switches():
    per_beat = {
        1: [c(10, 15, 0.8)],
        2: [c(12, 18, 0.8), c(50, 55, 0.5)],
    }
    result = resolve_overlaps(per_beat, max_per_beat=1)
    assert (result[1][0].start, result[1][0].end) == (10, 15)
    assert (result[2][0].start, result[2][0].end) == (50, 55)


def test_no_alternative_trims_to_non_overlapping_remainder():
    per_beat = {
        1: [c(10, 15, 0.9)],
        2: [c(12, 20, 0.5)],     # only candidate; first 3s overlap beat 1
    }
    result = resolve_overlaps(per_beat, max_per_beat=1, min_clip_seconds=1.5)
    trimmed = result[2][0]
    assert (trimmed.start, trimmed.end) == (15, 20)
    assert "trimmed" in trimmed.reason


def test_remainder_too_short_keeps_original_but_flags_it_and_beat_still_has_a_clip():
    per_beat = {
        1: [c(10, 15, 0.9)],
        2: [c(12, 16, 0.5)],     # remainder is only 1s, below the 1.5s minimum
    }
    result = resolve_overlaps(per_beat, max_per_beat=1, min_clip_seconds=1.5)
    assert len(result[2]) == 1                                # never left empty
    assert (result[2][0].start, result[2][0].end) == (12, 16)
    assert "overlaps footage used by another beat" in result[2][0].reason


def test_overlapping_candidates_within_same_beat_are_deduplicated():
    result = resolve_overlaps({1: [c(10, 15, 0.9), c(12, 17, 0.8), c(30, 35, 0.7)]}, max_per_beat=3)
    assert [(x.start, x.end) for x in result[1]] == [(10, 15), (30, 35)]


def test_max_per_beat_truncates_to_best_by_confidence():
    result = resolve_overlaps({1: [c(0, 2, 0.3), c(10, 12, 0.9), c(20, 22, 0.6)]}, max_per_beat=2)
    assert [x.confidence for x in result[1]] == [0.9, 0.6]


def test_pre_claimed_ranges_from_other_beats_are_respected():
    result = resolve_overlaps({1: [c(10, 15, 0.9), c(40, 45, 0.5)]}, max_per_beat=1, pre_claimed=[(8, 16)])
    assert (result[1][0].start, result[1][0].end) == (40, 45)


def test_beat_with_no_candidates_stays_empty():
    result = resolve_overlaps({1: [], 2: [c(0, 5)]}, max_per_beat=3)
    assert result[1] == []
    assert len(result[2]) == 1


def test_touching_ranges_do_not_count_as_overlap():
    result = resolve_overlaps({1: [c(0, 5, 0.9)], 2: [c(5, 10, 0.8)]}, max_per_beat=1)
    assert (result[2][0].start, result[2][0].end) == (5, 10)


def test_tiny_overlap_within_tolerance_ignored():
    result = resolve_overlaps({1: [c(0, 5.03, 0.9)], 2: [c(5, 10, 0.8)]}, max_per_beat=1)
    assert (result[2][0].start, result[2][0].end) == (5, 10)


def test_every_beat_with_candidates_keeps_at_least_one_even_when_everything_collides():
    per_beat = {i: [c(10, 20, 0.5)] for i in range(1, 5)}   # four beats, one identical range each
    result = resolve_overlaps(per_beat, max_per_beat=3)
    assert all(len(result[i]) >= 1 for i in per_beat)


def test_invalid_max_per_beat_rejected():
    try:
        resolve_overlaps({1: [c(0, 1)]}, max_per_beat=0)
        assert False, "expected ValueError"
    except ValueError:
        pass
