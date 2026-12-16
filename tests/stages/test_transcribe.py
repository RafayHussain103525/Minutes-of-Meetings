from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.schemas.transcript import TranscriptSegment, WordToken
from src.stages.transcribe import (
    accepts_parameter,
    build_segments,
    condense,
    confidence_reason,
    detect_track_language,
    foreign_script_chars,
    language_scores,
    load_hotwords,
    shift_segments,
    speaker_ranges,
    to_absolute,
    transcribe_track,
)


def _raw_segment(text: str, avg_logprob: float, start: float = 0.0, end: float = 1.0):
    return SimpleNamespace(
        text=text,
        start=start,
        end=end,
        avg_logprob=avg_logprob,
        no_speech_prob=0.05,
        compression_ratio=1.2,
        words=[
            SimpleNamespace(word=" cost", start=start, end=start + 0.2, probability=0.91),
            SimpleNamespace(word="ing", start=start + 0.2, end=start + 0.4, probability=0.55),
        ],
    )


def test_low_confidence_segments_are_flagged_not_dropped():
    segments = build_segments(
        [_raw_segment("costing theek hai", -0.4), _raw_segment("ghalat", -1.6, 1.0, 2.0)],
        low_confidence_logprob=-1.0,
        no_speech_threshold=0.6,
    )
    assert [segment.low_confidence for segment in segments] == [False, True]
    assert segments[1].text == "ghalat"


def test_high_no_speech_probability_flags_segment():
    raw = _raw_segment("background chatter", -0.3)
    raw.no_speech_prob = 0.95
    segments = build_segments([raw], low_confidence_logprob=-1.0, no_speech_threshold=0.6)
    assert segments[0].low_confidence is True


def test_words_and_ids_are_preserved():
    segments = build_segments(
        [_raw_segment("costing theek hai", -0.2)],
        low_confidence_logprob=-1.0,
        no_speech_threshold=0.6,
        segment_prefix="SPK_01-",
    )
    segment = segments[0]
    assert segment.segment_id == "SPK_01-0000"
    assert [word.word for word in segment.words] == ["cost", "ing"]
    assert segment.words[0].probability == pytest.approx(0.91)


def test_empty_segments_are_skipped():
    assert (
        build_segments(
            [_raw_segment("   ", -0.1)], low_confidence_logprob=-1.0, no_speech_threshold=0.6
        )
        == []
    )


def test_hotwords_file_is_parsed_and_deduplicated(tmp_path: Path):
    path = tmp_path / "hotwords.txt"
    path.write_text(
        "# comment\ncosting\n\nquoted amount\ncosting\nدفتر\n", encoding="utf-8"
    )
    words, prompt = load_hotwords(path, max_chars=500)
    assert words == ["costing", "quoted amount", "دفتر"]
    assert prompt is not None
    assert "quoted amount" in prompt


def test_missing_hotwords_file_is_not_an_error(tmp_path: Path):
    assert load_hotwords(tmp_path / "nope.txt", max_chars=100) == ([], None)


# --- WP4: decode turn ranges, keep absolute file time ------------------------
def _turn(start: float, end: float, speaker: str):
    return SimpleNamespace(start=start, end=end, speaker_id=speaker)


def test_speaker_ranges_pad_merge_and_clip_to_the_file():
    turns = [
        _turn(1.0, 2.0, "SPK_01"),
        _turn(2.1, 3.0, "SPK_01"),
        _turn(9.0, 10.0, "SPK_02"),
        _turn(0.0, 60.0, "SPK_01"),
    ]
    ranges = speaker_ranges(turns, "SPK_01", 30.0, pad_s=0.15, min_range_s=0.2)
    assert ranges == [(0.0, 30.0)]


def test_speaker_ranges_pack_nearby_turns_into_one_decode_window():
    turns = [_turn(1.0, 2.0, "SPK_01"), _turn(3.2, 4.0, "SPK_01"), _turn(20.0, 21.0, "SPK_01")]
    unmerged = speaker_ranges(turns, "SPK_01", 30.0, pad_s=0.0, merge_gap_s=0.0)
    packed = speaker_ranges(turns, "SPK_01", 30.0, pad_s=0.0, merge_gap_s=2.0)
    # every decode start costs a full 30 s encoder window, so packing matters
    assert unmerged == [(1.0, 2.0), (3.2, 4.0), (20.0, 21.0)]
    assert packed == [(1.0, 4.0), (20.0, 21.0)]


def test_speaker_ranges_leave_other_speakers_out():
    turns = [_turn(4.0, 6.0, "SPK_02"), _turn(20.0, 22.5, "SPK_01")]
    assert speaker_ranges(turns, "SPK_01", 30.0, pad_s=0.0) == [(20.0, 22.5)]
    assert speaker_ranges(turns, "SPK_03", 30.0) == []


def test_condense_splices_only_the_requested_ranges():
    import numpy as np

    samples = np.full(16_000 * 4, 0.3, dtype=np.float32)
    condensed, table = condense(samples, 16_000, [(0.0, 1.0), (2.5, 4.0)], fade_ms=0.0)
    assert condensed.size == 16_000 + 24_000  # 1.0 s + 1.5 s of the 4 s track
    assert table == [(0.0, 1.0, 0.0), (1.0, 1.5, 2.5)]


def test_to_absolute_maps_each_chunk_back_to_file_time():
    table = [(0.0, 1.0, 10.0), (1.0, 2.0, 20.0)]
    assert to_absolute(0.5, table) == pytest.approx(10.5)
    assert to_absolute(1.5, table) == pytest.approx(20.5)
    # Past the last chunk: clamp inside it rather than reporting impossible time.
    assert to_absolute(99.0, table) == pytest.approx(22.0)


def test_shift_segments_rewrites_segments_and_words():
    segment = TranscriptSegment(
        segment_id="SPK_01-0000",
        start=0.2,
        end=0.9,
        text="costing eleven million",
        avg_logprob=-0.2,
        words=[WordToken(word="costing", start=0.2, end=0.5)],
    )
    table = [(0.0, 4.0, 130.0)]
    shifted = shift_segments([segment], table)
    assert (shifted[0].start, shifted[0].end) == (130.2, 130.9)
    assert (shifted[0].words[0].start, shifted[0].words[0].end) == (130.2, 130.5)
    assert shifted[0].text == "costing eleven million"


def test_decode_never_walks_the_temperature_ladder():
    from config.settings import ASRSettings

    # The ladder turned a 9 s clip into 10+ minutes of CPU decoding.
    assert ASRSettings().temperature == 0.0


def test_accepts_parameter_sees_explicit_and_var_keyword_parameters():
    class Explicit:
        def transcribe(self, audio, language=None):
            ...

    class Passthrough:
        def transcribe(self, audio, **kwargs):
            ...

    assert accepts_parameter(Explicit().transcribe, "clip_timestamps") is False
    assert accepts_parameter(Passthrough().transcribe, "clip_timestamps") is True
    assert accepts_parameter(Explicit().transcribe, "language") is True
    assert accepts_parameter(None, "clip_timestamps") is False


def test_transcribe_track_reports_the_clock_of_the_audio_it_was_given():
    class FakeInfo:
        language = "pa"

    class FakeModel:
        def __init__(self):
            self.calls = []

        def transcribe(self, path, **kwargs):
            self.calls.append((path, kwargs))
            # faster-whisper reports clip hits in whole-file time already.
            return iter([_raw_segment("costing eleven million", -0.2, 130.0, 138.5)]), FakeInfo()

    model = FakeModel()
    kwargs = {"language": "pa"}
    segments, language = transcribe_track(
        model,
        "SPK_01.wav",
        kwargs=kwargs,
        segment_prefix="SPK_01-",
        low_confidence_logprob=-1.0,
        no_speech_threshold=None,
    )

    assert language == "pa"
    assert model.calls[0][1]["language"] == "pa"
    # No shifting inside: the condensed splice's own clock is passed through and
    # shift_segments() is the single place that converts it back.
    assert [(segment.start, segment.end) for segment in segments] == [(130.0, 138.5)]
    assert segments[0].segment_id == "SPK_01-0000"
    assert [word.word for word in segments[0].words] == ["cost", "ing"]


# --- WP7: the flag must fire on visibly wrong output --------------------------


def _garbled_segment(
    text: str,
    avg_logprob: float,
    probs: list[float],
    no_speech_prob: float = 0.05,
    start: float = 0.0,
):
    return SimpleNamespace(
        text=text,
        start=start,
        end=start + 2.0,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=1.4,
        words=[
            SimpleNamespace(word=f" w{i}", start=start, end=start + 0.2, probability=prob)
            for i, prob in enumerate(probs)
        ],
    )


def _flags(**kwargs) -> list[bool]:
    settings = {
        "low_confidence_logprob": -0.60,
        "no_speech_threshold": 0.60,
        "mean_word_prob": 0.50,
        "word_prob": 0.50,
        "word_share": 0.50,
    }
    settings.update(kwargs)
    return [s.low_confidence for s in build_segments(settings.pop("raw"), **settings)]


def test_recalibrated_logprob_flags_the_measured_garbage_band():
    """The clip's bad segments sat at -0.50..-0.76, so -1.0 flagged none of 23."""
    from config.settings import ASRSettings

    assert ASRSettings().low_confidence_logprob > -0.70
    flagged = _flags(
        raw=[
            _garbled_segment("ਕੇਲੋ ਮੈ ਗੱੀਤ੍ਤਾ?", -0.7029, [0.55, 0.58, 0.62, 0.60, 0.61]),
            _garbled_segment("costing eleven million", -0.31, [0.88, 0.91, 0.90, 0.86]),
        ]
    )
    assert flagged == [True, False]


def test_clean_meeting_speech_is_still_not_flagged():
    from config.settings import ASRSettings

    cfg = ASRSettings()
    segments = build_segments(
        [_garbled_segment("costing eleven million rupees", -0.34, [0.90, 0.88, 0.92, 0.86, 0.91])],
        low_confidence_logprob=cfg.low_confidence_logprob,
        no_speech_threshold=cfg.low_confidence_no_speech_prob,
        mean_word_prob=cfg.low_confidence_mean_word_prob,
        word_prob=cfg.low_confidence_word_prob,
        word_share=cfg.low_confidence_word_share,
    )
    assert segments[0].low_confidence is False
    assert segments[0].confidence_reason is None


def test_no_speech_probability_flags_when_the_decoder_threshold_is_none():
    """`no_speech_threshold=None` (keep every window) used to disable this signal."""
    segment = build_segments(
        [_garbled_segment("music bed", -0.30, [0.80, 0.80], no_speech_prob=0.95)],
        low_confidence_logprob=-0.60,
        no_speech_threshold=0.60,
    )[0]
    assert segment.low_confidence is True
    assert segment.confidence_reason == "no_speech"


def test_shattered_word_probabilities_flag_a_healthy_segment_logprob():
    segment = build_segments(
        [_garbled_segment("موسیقی کے بولو", -0.35, [0.30, 0.22, 0.41, 0.28])],
        low_confidence_logprob=-0.60,
        no_speech_threshold=None,
        mean_word_prob=0.50,
    )[0]
    assert segment.low_confidence is True
    assert segment.confidence_reason == "word_probability"


def test_confidence_reason_names_one_signal_and_prefers_logprob():
    assert confidence_reason(
        -0.9, 0.99, [0.1, 0.1], low_confidence_logprob=-0.6, low_confidence_no_speech=0.6
    ) == "logprob"
    assert confidence_reason(
        -0.2, 0.99, [0.9], low_confidence_logprob=-0.6, low_confidence_no_speech=0.6
    ) == "no_speech"
    assert confidence_reason(
        -0.2, 0.1, [0.9], low_confidence_logprob=-0.6, low_confidence_no_speech=0.6
    ) is None


def test_flag_thresholds_are_separate_from_the_decoder_threshold():
    from config.settings import ASRSettings

    cfg = ASRSettings()
    # None keeps every window in the decoder; the flag must not inherit that.
    assert cfg.no_speech_threshold is None
    assert cfg.low_confidence_no_speech_prob == pytest.approx(0.60)


def test_out_of_scope_script_is_flagged_even_with_a_healthy_logprob():
    """The clip's 23 pseudo-Gurmukhi segments scored -0.50 to -0.76: flag on script."""
    segment = build_segments(
        [_garbled_segment("ਕੇਲੋ ਮੈ ਗੱੀਤ੍ਤਾ? ਓ ਖਾਨੂ ਵ੉ਰੁ?", -0.30, [0.88, 0.91])],
        low_confidence_logprob=-0.60,
        no_speech_threshold=0.60,
        mean_word_prob=0.50,
    )[0]
    assert segment.low_confidence is True
    assert segment.confidence_reason == "script"
    # Gurmukhi, Bengali and Tamil are all outside the product's three scripts.
    assert "ਕ" in foreign_script_chars("ਕੇਲੋ ਮੈ")
    assert foreign_script_chars("নিকੰ ਤਾ") != []


def test_scope_scripts_are_not_flagged_by_the_script_check():
    for text in ("شیرو بھائی نے", "शेरू भाई ने", "Sheru bhai ne, 11 million"):
        assert foreign_script_chars(text) == []
        segment = build_segments(
            [_garbled_segment(text, -0.30, [0.88, 0.91])],
            low_confidence_logprob=-0.60,
            no_speech_threshold=0.60,
            mean_word_prob=0.50,
        )[0]
        assert segment.low_confidence is False
        assert segment.confidence_reason is None


def test_shift_segments_clamps_a_segment_that_crosses_spliced_chunks():
    """A 20.5 s decode was stretched to 125.3 s by independent end mapping."""
    segment = TranscriptSegment(segment_id="SPK_02-0003", start=1.0, end=9.0, text="x")
    table = [(0.0, 4.0, 10.0), (4.0, 6.0, 60.0)]
    shifted = shift_segments([segment], table)[0]
    # start maps into chunk 1 (10.0 + 1.0); the end may not leave that chunk.
    assert (shifted.start, shifted.end) == (11.0, 14.0)


def test_hotwords_prompt_respects_budget(tmp_path: Path):
    path = tmp_path / "hotwords.txt"
    path.write_text("\n".join(f"term{i:03d}" for i in range(200)), encoding="utf-8")
    _words, prompt = load_hotwords(path, max_chars=120)
    assert prompt is not None
    assert len(prompt) <= 120
    assert not prompt.endswith(",")


def _detector_model(probabilities: dict[str, float]):
    import numpy as np

    class _Backend:
        def detect_language(self, storage):
            return [[(f"<|{code}|>", prob) for code, prob in probabilities.items()]]

    class _Model:
        model = _Backend()

        @staticmethod
        def feature_extractor(chunk):
            return {"input_features": np.zeros((128, 3000), dtype=np.float32)}

    return _Model()


def test_language_scores_use_ctranslate2_head_and_skip_silence():
    """faster-whisper 1.0.3 has no detect_language, so the head is called directly.

    The old call passed a path to a missing method, returned None, and left every
    track decoded in the language Whisper guesses from the first 30 s - the music
    intro of this clip.
    """
    import numpy as np

    pytest.importorskip("ctranslate2")
    model = _detector_model({"hi": 0.60, "ur": 0.30, "en": 0.10})
    speech = np.full(16_000 * 60, 0.2, dtype=np.float32)
    scores = language_scores(model, speech, 16_000, windows=2)
    assert scores["hi"] == pytest.approx(0.60)
    assert scores["ur"] == pytest.approx(0.30)

    # Silence votes for nothing; it returned a confident language before.
    quiet = np.full(16_000 * 60, 1e-6, dtype=np.float32)
    assert language_scores(model, quiet, 16_000, windows=2) == {}


def test_detected_language_respects_the_candidate_scope():
    import numpy as np

    pytest.importorskip("ctranslate2")
    model = _detector_model({"hi": 0.60, "ur": 0.30, "en": 0.10})
    speech = np.full(16_000 * 60, 0.2, dtype=np.float32)
    # The product scope decides, not Whisper's global pick.
    assert detect_track_language(model, speech, 16_000, ("ur", "en")) == "ur"
    assert detect_track_language(model, speech, 16_000, ("ur", "hi", "en")) == "hi"
    assert detect_track_language(model, speech, 16_000, ("pa",)) is None
