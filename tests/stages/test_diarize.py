from __future__ import annotations

import pytest

from config.settings import DiarizationSettings
from src.schemas.diarization import DiarizationTurn, Voiceprint
from src.stages.diarize import (
    build_speaker_map,
    build_turns,
    central_slices,
    cluster_embeddings,
    low_cohesion_voiceprints,
    mark_overlaps,
    merge_pyannote_speakers,
    merge_small_clusters,
    pad_to_common_length,
    select_reference_segments,
    summarize_speakers,
    turns_from_labels,
    window_spans,
)


def test_speaker_map_follows_first_appearance():
    mapping = build_speaker_map(["SPEAKER_02", "SPEAKER_00", "SPEAKER_02", "SPEAKER_01"])
    assert mapping == {"SPEAKER_02": "SPK_01", "SPEAKER_00": "SPK_02", "SPEAKER_01": "SPK_03"}


def test_build_turns_trims_to_speech_and_splits_on_pauses():
    cfg = DiarizationSettings()
    turns = build_turns(
        [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}],
        [(0.0, 2.0), (3.0, 5.0)],
        cfg,
        {"SPEAKER_00": "SPK_01"},
    )
    assert [(turn.start, turn.end) for turn in turns] == [(0.0, 2.0), (3.0, 5.0)]
    assert all(turn.speaker_id == "SPK_01" for turn in turns)


def test_build_turns_drops_crumbs_and_merges_short_gaps():
    cfg = DiarizationSettings(merge_gap_s=1.5, min_turn_duration_s=0.4)
    turns = build_turns(
        [
            {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
            {"start": 5.1, "end": 5.2, "speaker": "SPEAKER_01"},
        ],
        [(0.0, 2.0), (3.0, 5.0), (5.1, 5.2)],
        cfg,
        {"SPEAKER_00": "SPK_01", "SPEAKER_01": "SPK_02"},
    )
    assert [(turn.start, turn.end, turn.speaker_id) for turn in turns] == [
        (0.0, 5.0, "SPK_01")
    ]


def test_mark_overlaps_flags_both_speakers():
    cfg = DiarizationSettings()
    turns = [
        DiarizationTurn(start=0.0, end=5.0, speaker_id="SPK_01"),
        DiarizationTurn(start=3.0, end=7.0, speaker_id="SPK_02"),
        DiarizationTurn(start=8.0, end=9.0, speaker_id="SPK_01"),
    ]
    marked, windows = mark_overlaps(turns, cfg)
    assert [(window.start, window.end) for window in windows] == [(3.0, 5.0)]
    assert windows[0].speaker_ids == ["SPK_01", "SPK_02"]
    assert [turn.overlap for turn in marked] == [True, True, False]


def test_reference_segments_prefer_long_clean_speech():
    cfg = DiarizationSettings(reference_max_segments=2)
    turns = [
        DiarizationTurn(start=0.0, end=2.0, speaker_id="SPK_01"),
        DiarizationTurn(start=4.0, end=7.0, speaker_id="SPK_01"),
        DiarizationTurn(start=8.0, end=10.0, speaker_id="SPK_01", overlap=True),
        DiarizationTurn(start=11.0, end=11.2, speaker_id="SPK_01"),
    ]
    speech = [(0.0, 2.0), (4.0, 7.0), (8.0, 10.0), (11.0, 11.2)]
    references = select_reference_segments(turns, speech, cfg)
    assert references["SPK_01"] == [(4.0, 7.0), (0.0, 2.0)]


def test_reference_segments_respect_total_budget():
    cfg = DiarizationSettings(reference_max_total_s=5.0, reference_max_segments=10)
    turns = [
        DiarizationTurn(start=0.0, end=3.0, speaker_id="SPK_01"),
        DiarizationTurn(start=5.0, end=8.0, speaker_id="SPK_01"),
    ]
    references = select_reference_segments(turns, [(0.0, 3.0), (5.0, 8.0)], cfg)
    assert references["SPK_01"] == [(0.0, 3.0)]


def test_window_spans_covers_speech_with_hop():
    spans = window_spans([(0.0, 5.0)], window_s=1.6, hop_s=0.8, min_window_s=0.8)
    assert spans[0] == (0.0, 1.6)
    assert spans[1] == (0.8, 2.4)
    assert spans[-1][1] == 5.0
    assert all(end > start for start, end in spans)


def test_window_spans_keeps_short_interjections():
    spans = window_spans([(0.0, 0.3), (2.0, 2.4)], window_s=1.6, hop_s=0.8, min_window_s=0.8)
    assert spans == [(0.0, 0.3), (2.0, 2.4)]


def test_window_spans_rejects_bad_geometry():
    import pytest

    with pytest.raises(ValueError):
        window_spans([(0.0, 1.0)], window_s=0.0, hop_s=0.5, min_window_s=0.2)


def test_cluster_embeddings_separates_two_voices():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.98, 0.02, 0.0],
        [0.0, 1.0, 0.0],
        [0.01, 0.99, 0.0],
    ]
    labels = cluster_embeddings(vectors, threshold=0.35, max_speakers=6)
    assert labels[0] == labels[1] != labels[2] == labels[3]


def test_cluster_embeddings_handles_degenerate_inputs():
    assert cluster_embeddings([], threshold=0.35, max_speakers=6) == []
    assert cluster_embeddings([[1.0, 0.0]], threshold=0.35, max_speakers=6) == [0]
    assert cluster_embeddings([[1.0, 0.0], [1.0, 0.0]], threshold=0.35, max_speakers=6) == [0, 0]


def test_cluster_embeddings_respects_max_speakers():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.1, 0.05],
    ]
    labels = cluster_embeddings(vectors, threshold=0.9, max_speakers=2)
    assert len(set(labels)) == 2


def test_turns_from_labels_merges_consecutive_and_drops_crumbs():
    spans = [(0.0, 1.6), (0.8, 2.4), (2.4, 3.0), (5.0, 5.2)]
    labels = [0, 0, 1, 1]
    turns = turns_from_labels(spans, labels, merge_gap_s=0.4, min_turn_s=0.4)
    assert turns == [(0.0, 2.4, 0), (2.4, 3.0, 1)]


def test_summarize_speakers_counts_overlap_turns():
    turns = [
        DiarizationTurn(start=0.0, end=2.0, speaker_id="SPK_01", overlap=True),
        DiarizationTurn(start=2.0, end=3.0, speaker_id="SPK_01"),
        DiarizationTurn(start=3.0, end=4.0, speaker_id="SPK_02"),
    ]
    profiles = summarize_speakers(turns)
    assert profiles[0].speaker_id == "SPK_01"
    assert profiles[0].turn_count == 2
    assert profiles[0].speech_s == 3.0
    assert profiles[0].overlap_turn_count == 1


# --- WP1: neighbouring windows must not manufacture overlaps -----------------
def test_adjacent_windows_with_different_labels_produce_no_overlap():
    cfg = DiarizationSettings()
    spans = window_spans([(0.0, 3.2)], window_s=1.6, hop_s=0.8, min_window_s=0.8)
    cores = central_slices(spans, [(0.0, 3.2)], hop_s=0.8)
    # Window 0 says SPK_01, window 1 and 2 say SPK_02: the old code reported the
    # shared 0.8 s of every pair as an overlap of two speakers.
    labels = [0, 1, 1]
    turns = turns_from_labels(cores, labels, merge_gap_s=0.35, min_turn_s=0.4)
    speaker_turns = [
        DiarizationTurn(start=start, end=end, speaker_id=f"SPK_{label + 1:02d}")
        for start, end, label in turns
    ]
    _marked, windows = mark_overlaps(speaker_turns, cfg)
    assert windows == []
    assert all(not turn.overlap for turn in speaker_turns)


def test_central_slices_cover_the_speech_region_exactly():
    spans = window_spans([(0.0, 5.0)], window_s=1.6, hop_s=0.8, min_window_s=0.8)
    cores = central_slices(spans, [(0.0, 5.0)], hop_s=0.8)
    assert len(cores) == len(spans)
    assert cores[0][0] == 0.0
    assert cores[-1][1] == 5.0
    for (_, previous_end), (next_start, _) in zip(cores, cores[1:]):
        # Contiguous and non-overlapping: no shared seconds anywhere.
        assert next_start == pytest.approx(previous_end, abs=1e-3)
    assert sum(end - start for start, end in cores) == pytest.approx(5.0, abs=1e-3)


def test_central_slices_keep_short_interjection_whole():
    spans = [(0.0, 0.3), (2.0, 2.4)]
    cores = central_slices(spans, [(0.0, 0.3), (2.0, 2.4)], hop_s=0.8)
    assert cores == [(0.0, 0.3), (2.0, 2.4)]


def test_central_slices_reject_bad_hop():
    with pytest.raises(ValueError):
        central_slices([(0.0, 1.0)], [(0.0, 1.0)], hop_s=0.0)


# --- WP2: tiny clusters are noise, not participants --------------------------
def test_merge_small_clusters_absorbs_the_tiny_cluster():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.99, 0.05, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.99, 0.05],
        [0.72, 0.69, 0.0],
    ]
    labels = [0, 0, 1, 1, 2]
    speech_s = [20.0, 18.0, 25.0, 22.0, 1.2]
    merged, merges = merge_small_clusters(vectors, labels, speech_s, min_speech_s=3.5)
    assert len(set(merged)) == 2
    assert merged[4] in (merged[0], merged[2])
    assert merges == [(2, 0)]


def test_merge_small_clusters_keeps_supported_clusters():
    vectors = [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]
    labels = [0, 1, 0]
    speech_s = [10.0, 12.0, 8.0]
    merged, merges = merge_small_clusters(vectors, labels, speech_s, min_speech_s=3.5)
    assert merged == [0, 1, 0]
    assert merges == []


def test_merge_small_clusters_never_collapses_the_last_cluster():
    merged, merges = merge_small_clusters([[1.0, 0.0]], [0], [0.5], min_speech_s=3.5)
    assert merged == [0]
    assert merges == []


def test_low_cohesion_voiceprints_flags_only_incoherent_voices():
    loose = Voiceprint(
        speaker_id="SPK_01", embedding=[1.0, 0.0], backend="ecapa", model_id="test", cohesion=0.41
    )
    tight = Voiceprint(
        speaker_id="SPK_02", embedding=[0.0, 1.0], backend="ecapa", model_id="test", cohesion=0.82
    )
    unknown = Voiceprint(
        speaker_id="SPK_03", embedding=[0.0, 1.0], backend="ecapa", model_id="test", cohesion=None
    )
    flagged = low_cohesion_voiceprints([loose, tight, unknown])
    assert [voiceprint.speaker_id for voiceprint in flagged] == ["SPK_01"]


def _vp(speaker_id: str, embedding: list[float], cohesion: float | None) -> Voiceprint:
    return Voiceprint(
        speaker_id=speaker_id,
        embedding=embedding,
        backend="wespeaker_onnx",
        model_id="test",
        segment_count=3,
        speech_s=10.0,
        cohesion=cohesion,
    )


def test_pyannote_merge_absorbs_tiny_cluster_and_reports_it():
    turns = [
        DiarizationTurn(start=0.0, end=20.0, speaker_id="SPK_01"),
        DiarizationTurn(start=20.0, end=21.0, speaker_id="SPK_03"),
        DiarizationTurn(start=21.0, end=40.0, speaker_id="SPK_02"),
    ]
    voiceprints = [
        _vp("SPK_01", [1.0, 0.0], 0.9),
        _vp("SPK_02", [0.0, 1.0], 0.9),
    ]
    merged, remaining, suppressed, skipped = merge_pyannote_speakers(
        turns, voiceprints, DiarizationSettings()
    )
    assert [item["speaker_id"] for item in suppressed] == ["SPK_03"]
    assert suppressed[0]["reason"] == "tiny"
    assert suppressed[0]["merged_into"] in {"SPK_01", "SPK_02"}
    assert {turn.speaker_id for turn in merged} == {"SPK_01", "SPK_02"}
    assert len(remaining) == 2
    assert skipped == []


def test_pyannote_merge_low_cohesion_merges_only_close_voice():
    turns = [
        DiarizationTurn(start=0.0, end=20.0, speaker_id="SPK_01"),
        DiarizationTurn(start=20.0, end=40.0, speaker_id="SPK_02"),
    ]
    close = [
        _vp("SPK_01", [1.0, 0.0], 0.9),
        _vp("SPK_02", [0.95, 0.31], 0.30),
    ]
    merged, remaining, suppressed, skipped = merge_pyannote_speakers(
        turns, close, DiarizationSettings()
    )
    assert [item["speaker_id"] for item in suppressed] == ["SPK_02"]
    assert suppressed[0]["reason"] == "low_cohesion"
    assert len(remaining) == 1
    assert skipped == []


def test_pyannote_merge_keeps_low_cohesion_when_no_close_voice():
    turns = [
        DiarizationTurn(start=0.0, end=20.0, speaker_id="SPK_01"),
        DiarizationTurn(start=20.0, end=40.0, speaker_id="SPK_02"),
    ]
    far = [
        _vp("SPK_01", [1.0, 0.0], 0.9),
        _vp("SPK_02", [0.0, 1.0], 0.30),
    ]
    merged, remaining, suppressed, skipped = merge_pyannote_speakers(
        turns, far, DiarizationSettings()
    )
    assert suppressed == []
    assert len(remaining) == 2
    assert len(skipped) == 1
    assert "kept as a separate speaker" in skipped[0]
    assert {turn.speaker_id for turn in merged} == {"SPK_01", "SPK_02"}


def test_pyannote_merge_enforces_max_speakers_bound():
    turns = [
        DiarizationTurn(start=float(i * 10), end=float(i * 10 + 8), speaker_id=f"SPK_{i + 1:02d}")
        for i in range(4)
    ]
    voiceprints = [
        _vp(f"SPK_{i + 1:02d}", [1.0, float(i) * 0.05], 0.6 + i * 0.05)
        for i in range(4)
    ]
    cfg = DiarizationSettings(max_speakers=2)
    _merged, remaining, suppressed, _skipped = merge_pyannote_speakers(
        turns, voiceprints, cfg
    )
    assert len(remaining) == 2
    assert len(suppressed) == 2
    assert all(item["reason"] in {"low_cohesion", "max_speakers"} for item in suppressed)


def test_diarization_schema_reports_suppressed_speakers_and_cohesion():
    from src.schemas.diarization import DiarizationResult

    result = DiarizationResult(
        audio_path="a.wav",
        duration_s=10.0,
        sample_rate=16000,
        suppressed_speakers=["SPK_03"],
        speaker_cohesion={"SPK_01": 0.9},
    )
    assert result.suppressed_speakers == ["SPK_03"]
    assert result.speaker_cohesion == {"SPK_01": 0.9}


def test_pad_to_common_length_zero_pads_short_windows():
    torch = pytest.importorskip("torch")
    batch = pad_to_common_length(
        [torch.ones(3), torch.ones(5), torch.ones(4)], torch
    )
    assert tuple(batch.shape) == (3, 5)
    assert torch.equal(batch[0, 3:], torch.zeros(2))
    assert torch.equal(batch[2, 4:], torch.zeros(1))
