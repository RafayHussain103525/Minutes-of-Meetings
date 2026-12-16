"""Cosine matching between separated streams and global speaker voiceprints."""

from __future__ import annotations

import math
from collections.abc import Sequence


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 1e-12:
        return [0.0 for _ in vector]
    return [float(value) / norm for value in vector]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"embedding dimension mismatch: {len(left)} vs {len(right)}")
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, numerator / (left_norm * right_norm)))


def cosine_matrix(
    streams: Sequence[Sequence[float]], voiceprints: Sequence[Sequence[float]]
) -> list[list[float]]:
    return [[cosine(stream, print_) for print_ in voiceprints] for stream in streams]


def assign(
    scores: Sequence[Sequence[float]], threshold: float
) -> list[tuple[int, int, float]]:
    """One-to-one assignment of streams to speakers above ``threshold``.

    Uses the Hungarian algorithm when scipy is available (optimal), and falls
    back to greedy best-first matching otherwise. Returns
    ``(stream_index, speaker_index, score)`` triples, ordered by stream index.
    """
    if not scores or not scores[0]:
        return []
    pairs = _hungarian(scores)
    accepted = [
        (row, col, float(scores[row][col]))
        for row, col in pairs
        if float(scores[row][col]) >= threshold
    ]
    return sorted(accepted, key=lambda item: item[0])


def _hungarian(scores: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # pragma: no cover - scipy ships with the GPU image
        return _greedy(scores)
    matrix = np.asarray(scores, dtype=np.float64)
    rows, cols = linear_sum_assignment(-matrix)
    return list(zip(rows.tolist(), cols.tolist(), strict=True))


def _greedy(scores: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    candidates = [
        (float(scores[row][col]), row, col)
        for row in range(len(scores))
        for col in range(len(scores[row]))
    ]
    candidates.sort(reverse=True)
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, row, col in candidates:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        pairs.append((row, col))
    return pairs
