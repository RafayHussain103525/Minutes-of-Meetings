"""Pure interval arithmetic: overlap windows, merging, coverage.

Kept dependency-free and side-effect-free so the trickiest part of the
pipeline (deciding *where* speakers actually talk over each other) is unit
testable without audio, models or a GPU.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

Interval = tuple[float, float]

EPSILON = 1e-9


def merge(intervals: Sequence[Interval], gap: float = 0.0) -> list[Interval]:
    """Sort and coalesce intervals, bridging gaps up to ``gap`` seconds."""
    cleaned = sorted((float(start), float(end)) for start, end in intervals if end > start)
    merged: list[list[float]] = []
    for start, end in cleaned:
        if merged and start - merged[-1][1] <= gap + EPSILON:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def clip(interval: Interval, bounds: Interval) -> Interval | None:
    start = max(interval[0], bounds[0])
    end = min(interval[1], bounds[1])
    return (start, end) if end > start else None


def length(interval: Interval) -> float:
    return max(0.0, interval[1] - interval[0])


def total_length(intervals: Sequence[Interval]) -> float:
    return sum(length(interval) for interval in merge(intervals))


def intersect(left: Sequence[Interval], right: Sequence[Interval]) -> list[Interval]:
    """Every sub-span where ``left`` and ``right`` are both active."""
    result: list[Interval] = []
    right_norm = merge(right)
    for start, end in merge(left):
        for other_start, other_end in right_norm:
            low = max(start, other_start)
            high = min(end, other_end)
            if high > low:
                result.append((low, high))
    return merge(result)


def subtract(intervals: Sequence[Interval], holes: Sequence[Interval]) -> list[Interval]:
    """``intervals`` minus ``holes`` (both normalised first)."""
    result: list[Interval] = []
    holes_norm = merge(holes)
    for start, end in merge(intervals):
        cursor = start
        for hole_start, hole_end in holes_norm:
            if hole_end <= cursor:
                continue
            if hole_start >= end:
                break
            if hole_start > cursor:
                result.append((cursor, min(hole_start, end)))
            cursor = max(cursor, hole_end)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


def covered_seconds(intervals: Sequence[Interval], start: float, end: float) -> float:
    """Seconds of ``[start, end)`` covered by ``intervals``."""
    if end <= start:
        return 0.0
    clipped = [span for span in (clip(iv, (start, end)) for iv in merge(intervals)) if span]
    return total_length(clipped)


def coverage(intervals: Sequence[Interval], start: float, end: float) -> float:
    """Fraction (0..1) of ``[start, end)`` covered by ``intervals``."""
    if end <= start:
        return 0.0
    return covered_seconds(intervals, start, end) / (end - start)


def find_overlap_windows(
    by_speaker: Mapping[str, Sequence[Interval]],
    *,
    min_duration: float = 0.0,
    gap_tolerance: float = 0.0,
) -> list[tuple[float, float, tuple[str, ...]]]:
    """Return spans where >= 2 speakers are simultaneously active.

    Sweep-line over per-speaker activity, so the result is exact rather than a
    fixed-grid approximation (a 20 ms grid would miss short interjections and
    invent overlaps at boundaries).
    """
    events: list[tuple[float, int, str]] = []
    for speaker_id, intervals in by_speaker.items():
        for start, end in merge(intervals):
            if end - start <= EPSILON:
                continue
            events.append((start, 1, speaker_id))
            events.append((end, -1, speaker_id))
    if not events:
        return []

    # Ends are processed before starts at the same timestamp: back-to-back
    # turns must not count as an overlap.
    events.sort(key=lambda event: (event[0], 0 if event[1] < 0 else 1))

    active: Counter[str] = Counter()
    pieces: list[tuple[float, float, tuple[str, ...]]] = []
    previous = events[0][0]
    for timestamp, delta, speaker_id in events:
        if timestamp - previous > EPSILON:
            speakers = tuple(sorted(name for name, count in active.items() if count > 0))
            if len(speakers) >= 2:
                pieces.append((previous, timestamp, speakers))
        if delta > 0:
            active[speaker_id] += 1
        else:
            active[speaker_id] -= 1
            if active[speaker_id] <= 0:
                active.pop(speaker_id, None)
        previous = timestamp

    coalesced: list[list[object]] = []
    for start, end, speakers in pieces:
        if (
            coalesced
            and coalesced[-1][2] == speakers
            and start - float(coalesced[-1][1]) <= gap_tolerance + EPSILON
        ):
            coalesced[-1][1] = end
        else:
            coalesced.append([start, end, speakers])

    return [
        (float(start), float(end), speakers)  # type: ignore[arg-type]
        for start, end, speakers in coalesced
        if float(end) - float(start) >= min_duration - EPSILON
    ]


def silence_spans(intervals: Sequence[Interval], duration: float) -> list[Interval]:
    return subtract([(0.0, duration)], intervals)
