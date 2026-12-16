from __future__ import annotations

import numpy as np
import pytest

from config.settings import SeparationSettings
from src.schemas.diarization import DiarizationTurn, OverlapWindow, Voiceprint
from src.schemas.separation import ClipSource
from src.stages.separate import (
    coerce_streams,
    match_streams,
    plan_clean_segments,
    separation_windows,
    voiced_ratio,
)


def _voiceprint(speaker: str, vector: list[float]) -> Voiceprint:
    return Voiceprint(
        speaker_id=speaker, embedding=vector, backend="ecapa", model_id="ecapa"
    )


def test_plan_keeps_only_single_speaker_audio():
    turns = [
        DiarizationTurn(start=0.0, end=10.0, speaker_id="SPK_01", overlap=True),
        DiarizationTurn(start=4.0, end=6.0, speaker_id="SPK_02", overlap=True),
    ]
    windows = [OverlapWindow(start=4.0, end=6.0, speaker_ids=["SPK_01", "SPK_02"])]
    planned = plan_clean_segments(turns, windows, min_clip_s=0.25, merge_gap_s=0.4)
    assert planned == [("SPK_01", 0.0, 4.0), ("SPK_01", 6.0, 10.0)]


def test_plan_merges_consecutive_turns_of_one_speaker():
    turns = [
        DiarizationTurn(start=0.0, end=2.0, speaker_id="SPK_01"),
        DiarizationTurn(start=2.2, end=4.0, speaker_id="SPK_01"),
    ]
    planned = plan_clean_segments(turns, [], min_clip_s=0.25, merge_gap_s=0.4)
    assert planned == [("SPK_01", 0.0, 4.0)]


def test_plan_drops_clips_below_minimum():
    turns = [DiarizationTurn(start=0.0, end=0.1, speaker_id="SPK_01")]
    assert plan_clean_segments(turns, [], min_clip_s=0.25, merge_gap_s=0.4) == []


def test_separation_windows_pad_and_clamp():
    cfg = SeparationSettings()
    window = OverlapWindow(start=5.0, end=7.0, speaker_ids=["SPK_01", "SPK_02"])
    planned = separation_windows([window], duration=100.0, cfg=cfg)
    assert planned[0][1] == [(4.85, 7.15)]

    at_start = OverlapWindow(start=0.0, end=1.0, speaker_ids=["SPK_01", "SPK_02"])
    assert separation_windows([at_start], duration=100.0, cfg=cfg)[0][1] == [(0.0, 1.15)]


def test_separation_windows_split_long_overlaps():
    cfg = SeparationSettings(max_window_s=12.0)
    window = OverlapWindow(start=0.0, end=20.0, speaker_ids=["SPK_01", "SPK_02"])
    crops = separation_windows([window], duration=100.0, cfg=cfg)[0][1]
    assert len(crops) == 2
    assert crops[0] == (0.0, 12.0)
    assert crops[1][1] == pytest.approx(20.15)


def test_separation_windows_skip_too_short():
    cfg = SeparationSettings(min_window_s=0.4)
    # 50 ms of overlap plus 2 x 150 ms of context is still below the minimum.
    window = OverlapWindow(start=1.0, end=1.05, speaker_ids=["SPK_01", "SPK_02"])
    assert separation_windows([window], duration=10.0, cfg=cfg) == []


def test_match_streams_uses_voiceprints_not_order():
    prints = [_voiceprint("SPK_01", [1.0, 0.0]), _voiceprint("SPK_02", [0.0, 1.0])]
    mapping, unmatched = match_streams([[0.05, 0.95], [0.9, 0.1]], prints, threshold=0.55)
    assert mapping[0][0] == "SPK_02"
    assert mapping[1][0] == "SPK_01"
    assert unmatched == 0
    assert all(score > 0.9 for _, score in mapping.values())


def test_match_streams_flags_ambiguous_but_keeps_audio():
    prints = [_voiceprint("SPK_01", [1.0, 0.0]), _voiceprint("SPK_02", [0.0, 1.0])]
    mapping, unmatched = match_streams([[0.5, 0.5]], prints, threshold=0.9)
    assert unmatched == 1
    assert mapping[0][0] in {"SPK_01", "SPK_02"}


def test_match_streams_without_voiceprints():
    assert match_streams([[0.1, 0.2]], [], threshold=0.5) == ({}, 1)


def test_coerce_streams_accepts_clearvoice_dict_and_transposed_arrays():
    streams = coerce_streams({"MossFormer2_SS_16K": np.zeros((2, 100), dtype=np.float32)})
    assert len(streams) == 2
    assert streams[0].shape == (100,)

    transposed = coerce_streams(np.zeros((100, 2), dtype=np.float32))
    assert len(transposed) == 2

    single = coerce_streams([np.zeros(10, dtype=np.float32)])
    assert len(single) == 1


def test_voiced_ratio_ignores_silence():
    silence = np.zeros(16_000, dtype=np.float32)
    assert voiced_ratio(silence, 16_000) == 0.0
    loud = np.full(16_000, 0.5, dtype=np.float32)
    assert voiced_ratio(loud, 16_000) == pytest.approx(1.0)


def test_clip_source_enum_is_stable():
    assert ClipSource.CLEAN.value == "clean"
    assert ClipSource.SEPARATED.value == "separated"
