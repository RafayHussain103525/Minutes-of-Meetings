from __future__ import annotations

import pytest

from src.utils.matching import assign, cosine, cosine_matrix, l2_normalize


def test_l2_normalize_and_cosine():
    vector = l2_normalize([3.0, 4.0])
    assert vector == pytest.approx([0.6, 0.8])
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_rejects_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine([1.0, 2.0], [1.0])


def test_cosine_matrix_shape():
    matrix = cosine_matrix([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]])
    assert matrix == [[1.0, 0.0], [0.0, 1.0]]


def test_assign_is_not_positional():
    scores = [[0.1, 0.9], [0.8, 0.2]]
    matched = assign(scores, threshold=0.5)
    assert matched == [(0, 1, 0.9), (1, 0, 0.8)]


def test_assign_drops_pairs_below_threshold():
    scores = [[0.2, 0.3], [0.1, 0.15]]
    assert assign(scores, threshold=0.55) == []


def test_assign_never_reuses_a_speaker():
    scores = [[0.9, 0.85], [0.8, 0.7]]
    matched = assign(scores, threshold=0.1)
    columns = [column for _, column, _ in matched]
    assert len(columns) == len(set(columns)) == 2


def test_assign_handles_empty_input():
    assert assign([], 0.5) == []
