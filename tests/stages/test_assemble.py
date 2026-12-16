from __future__ import annotations

import numpy as np
import pytest

from src.stages.assemble import overlay_clips


def test_overlay_preserves_absolute_timeline():
    canvas = overlay_clips(2.0, 1_000, [(np.ones(500, dtype=np.float32), 1.0)])
    assert canvas.shape == (2_000,)
    assert np.all(canvas[:1_000] == 0.0)
    assert np.all(canvas[1_000:1_500] == 1.0)
    assert np.all(canvas[1_500:] == 0.0)


def test_overlay_is_additive_and_clipped():
    canvas = overlay_clips(
        1.0,
        100,
        [(np.full(100, 0.8, dtype=np.float32), 0.0), (np.full(100, 0.8, dtype=np.float32), 0.0)],
    )
    assert canvas.max() == pytest.approx(1.0)


def test_overlay_ignores_clips_beyond_duration():
    canvas = overlay_clips(1.0, 100, [(np.ones(50, dtype=np.float32), 5.0)])
    assert canvas.shape == (100,)
    assert canvas.sum() == 0.0


def test_overlay_truncates_clip_at_timeline_end():
    canvas = overlay_clips(1.0, 100, [(np.ones(150, dtype=np.float32), 0.5)])
    assert canvas.shape == (100,)
    assert canvas[50:].sum() == pytest.approx(50.0)
