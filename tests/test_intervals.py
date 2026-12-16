from __future__ import annotations

import pytest

from src.utils import intervals


def test_merge_bridges_small_gaps_only():
    merged = intervals.merge([(0.0, 1.0), (1.2, 2.0), (5.0, 6.0)], gap=0.25)
    assert merged == [(0.0, 2.0), (5.0, 6.0)]


def test_subtract_removes_holes_and_keeps_edges():
    result = intervals.subtract([(0.0, 10.0)], [(4.0, 6.0)])
    assert result == [(0.0, 4.0), (6.0, 10.0)]


def test_intersect_is_exact():
    assert intervals.intersect([(0.0, 5.0)], [(2.0, 8.0)]) == [(2.0, 5.0)]
    assert intervals.intersect([(0.0, 1.0)], [(1.0, 2.0)]) == []


def test_coverage_fraction():
    assert intervals.coverage([(0.0, 1.0), (2.0, 3.0)], 0.0, 4.0) == pytest.approx(0.5)
    assert intervals.coverage([], 0.0, 4.0) == 0.0


def test_overlap_windows_require_two_speakers():
    windows = intervals.find_overlap_windows(
        {"A": [(0.0, 2.0)], "B": [(2.0, 4.0)]}, min_duration=0.0
    )
    assert windows == []


def test_overlap_windows_detect_and_report_speakers():
    windows = intervals.find_overlap_windows(
        {"A": [(0.0, 5.0)], "B": [(3.0, 7.0)]}, min_duration=0.25
    )
    assert windows == [(3.0, 5.0, ("A", "B"))]


def test_overlap_windows_drop_short_interjections():
    windows = intervals.find_overlap_windows(
        {"A": [(0.0, 5.0)], "B": [(3.0, 3.1)]}, min_duration=0.25
    )
    assert windows == []


def test_three_way_overlap_splits_when_speaker_set_changes():
    windows = intervals.find_overlap_windows(
        {"A": [(0.0, 6.0)], "B": [(1.0, 6.0)], "C": [(2.0, 6.0)]}
    )
    assert windows == [(1.0, 2.0, ("A", "B")), (2.0, 6.0, ("A", "B", "C"))]


def test_gap_tolerance_bridges_tiny_single_speaker_dips():
    windows = intervals.find_overlap_windows(
        {"A": [(0.0, 5.0)], "B": [(1.0, 2.0), (2.05, 4.0)]},
        gap_tolerance=0.1,
    )
    assert windows == [(1.0, 4.0, ("A", "B"))]


def test_zero_gap_tolerance_keeps_dips_apart():
    windows = intervals.find_overlap_windows(
        {"A": [(0.0, 5.0)], "B": [(1.0, 2.0), (2.05, 4.0)]},
        gap_tolerance=0.0,
    )
    assert windows == [(1.0, 2.0, ("A", "B")), (2.05, 4.0, ("A", "B"))]


def test_silence_spans_complement():
    assert intervals.silence_spans([(1.0, 2.0)], 3.0) == [(0.0, 1.0), (2.0, 3.0)]
