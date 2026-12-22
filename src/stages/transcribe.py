"""Stage 6 - multilingual ASR, per speaker track.

Two runtimes, one model in RAM at a time:

* ``AI_ASR__RUNTIME=ct2``  faster-whisper / CTranslate2 INT8, 12 CPU threads
  (the measured path);
* ``AI_ASR__RUNTIME=onnx`` optimum ONNX Runtime, experimental (no word
  timestamps and no log-probabilities, so the confidence flag is weaker).

Language is decided per track: a configured ``AI_ASR__LANGUAGE`` wins, else
:func:`language_scores` runs CTranslate2's language head on several speech
windows and :func:`choose_language` picks the best code inside
``AI_ASR__LANGUAGE_CANDIDATES`` ({"ur", "hi", "en"}). Urdu, English **and
Hinglish** are the product's scope, so ``hi`` is a candidate: Hindi/Punjabi
speech read as Urdu is unreadable, and on the measured clip ``hi`` produced the
real words while ``ur`` produced none. Flagged segments get a second pass from
the rescue model *after* the primary model is unloaded, so the two Whisper
models are never resident together. The rescue decodes in the track's own
language and keeps the higher-confidence text.

faster-whisper emits *native script* (Urdu/Arabic + Latin English) because that
is where its accuracy is highest; romanisation happens in Stage 7.
Low-confidence segments are flagged, never dropped.

The flag used to be one signal only — ``avg_logprob < -1.0`` — which is the
decoder's *drop* threshold, not a sensible flag: on the Punjabi/Hinglish test
clip the mean log-probability of visibly wrong output was -0.50 to -0.76, so
0 of 23 segments were flagged. It is now a four-signal check (:func:`confidence_reason`):
log-probability, ``no_speech_prob``, the mean word probability, and the share
of words decoded below a coin flip.

A speaker track is a full-length silent canvas, so only that speaker's turn
ranges are decoded: the turns are spliced into one short signal (:func:`condense`)
and every returned time is mapped back onto the meeting timeline
(:func:`shift_segments`), which is what Stage 7 aligns on.

Text is checked against the product's three scripts (Arabic/Urdu, Devanagari,
Latin). The clip's Punjabi pin produced pseudo-Gurmukhi full of Bengali and
Tamil characters, and the log-probability of that output was healthy, so script
is a separate flag: a segment in an out-of-scope script is reported as garbage
instead of being counted as a good decode.

The two decode-safety thresholds are configured, not defaults: allowing every
decode (``log_prob_threshold=None``) made Whisper invent vocabulary over the
background music, and ``no_speech_threshold=0.6`` silently discarded the first
100 s of this clip.
"""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.schemas.common import StageName
from src.schemas.diarization import DiarizationResult
from src.schemas.media import TrackManifest
from src.schemas.transcript import RawTranscript, SpeakerTranscript, TranscriptSegment, WordToken
from src.runtime.audio_llm import AudioLLMError, AudioLLMTranscriber, transcribe_ranges
from src.stages.base import BaseStage, StageDependencyError, StageError, optional_import
from src.utils import audio, intervals

_WHISPER_HINT = "pip install faster-whisper"
_ONNX_HINT = (
    "pip install 'optimum[onnxruntime]' transformers, then "
    "scripts/export_models_onnx.py --model whisper"
)

# Only three scripts are in scope: Arabic/Urdu, Devanagari, Latin. Everything
# else (Gurmukhi, Bengali, Gujarati, Tamil, Telugu, CJK, ...) means the decoder
# left the product's language set and the text is garbage for this user.
_ALLOWED_RANGES = (
    (0x0600, 0x06FF),  # Arabic / Urdu
    (0x0750, 0x077F),  # Arabic Supplement
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
    (0x0900, 0x097F),  # Devanagari
    (0x0041, 0x005A),  # A-Z
    (0x0061, 0x007A),  # a-z
    (0x00C0, 0x024F),  # Latin-1 Supplement / Extended-A and -B
)
_ALLOWED_PUNCTUATION = set(" \t\n.,;:!?'\"()[]-–—/&%+*…،؛؟۔·")


def foreign_script_chars(text: str) -> list[str]:
    """Characters outside Arabic, Devanagari and Latin (sorted, unique).

    Digits and punctuation are script-neutral and never reported. An empty list
    means the text stays inside the product's language scope.
    """
    foreign = {
        char
        for char in text
        if not char.isdigit()
        and char not in _ALLOWED_PUNCTUATION
        and not any(low <= ord(char) <= high for low, high in _ALLOWED_RANGES)
    }
    return sorted(foreign)


def load_hotwords(path: Path, max_chars: int) -> tuple[list[str], str | None]:
    """Read the editable vocabulary file into an ``initial_prompt``."""
    if not path.is_file():
        return [], None
    terms: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line in seen:
            continue
        seen.add(line)
        terms.append(line)
    if not terms:
        return [], None
    prefix = "Company vocabulary for accurate spelling: "
    budget = max_chars - len(prefix)
    if budget <= 0:
        return terms, None
    chosen: list[str] = []
    used = 0
    for term in terms:
        addition = len(term) + (2 if chosen else 0)
        if used + addition > budget:
            break
        chosen.append(term)
        used += addition
    if not chosen:
        return terms, None
    return terms, prefix + ", ".join(chosen)


def confidence_reason(
    avg_logprob: float | None,
    no_speech_prob: float | None,
    word_probs: Sequence[float],
    *,
    low_confidence_logprob: float,
    low_confidence_no_speech: float | None,
    mean_word_prob: float = 0.0,
    word_prob: float = 0.0,
    word_share: float = 0.0,
) -> str | None:
    """Which confidence signal failed, or ``None`` when the decode looks sane.

    Four independent signals because each one misses a different failure. A
    music bed inflates nothing but ``no_speech_prob``; a repetition-free but
    garbled decode can keep a healthy segment log-probability while its word
    probabilities collapse. The reason string is kept so the report can say
    *why* a segment is untrusted instead of just counting flags.
    """
    if avg_logprob is not None and float(avg_logprob) < low_confidence_logprob:
        return "logprob"
    if (
        low_confidence_no_speech is not None
        and no_speech_prob is not None
        and float(no_speech_prob) > low_confidence_no_speech
    ):
        return "no_speech"
    if word_probs:
        mean = sum(word_probs) / len(word_probs)
        if mean_word_prob > 0.0 and mean < mean_word_prob:
            return "word_probability"
        if word_prob > 0.0 and word_share > 0.0:
            shaky = sum(1 for prob in word_probs if prob < word_prob)
            if shaky / len(word_probs) >= word_share:
                return "word_confidence"
    return None


def build_segments(
    raw_segments: Iterable[Any],
    *,
    low_confidence_logprob: float,
    no_speech_threshold: float | None,
    mean_word_prob: float = 0.0,
    word_prob: float = 0.0,
    word_share: float = 0.0,
    segment_prefix: str = "S",
) -> list[TranscriptSegment]:
    """Convert faster-whisper segments into contracts, flagging low confidence.

    ``no_speech_threshold`` here is the *flag* threshold
    (``ASRSettings.low_confidence_no_speech_prob``), not the decoder threshold
    of the same name, which is ``None`` so that Whisper keeps the windows.
    """
    segments: list[TranscriptSegment] = []
    for index, raw in enumerate(raw_segments):
        text = str(getattr(raw, "text", "") or "").strip()
        if not text:
            continue
        words = []
        for raw_word in getattr(raw, "words", None) or []:
            token = str(getattr(raw_word, "word", "") or "").strip()
            if not token:
                continue
            words.append(
                WordToken(
                    word=token,
                    start=max(0.0, float(getattr(raw_word, "start", 0.0) or 0.0)),
                    end=max(0.0, float(getattr(raw_word, "end", 0.0) or 0.0)),
                    probability=(
                        float(raw_word.probability)
                        if getattr(raw_word, "probability", None) is not None
                        else None
                    ),
                )
            )
        start = max(0.0, float(getattr(raw, "start", 0.0) or 0.0))
        end = max(start, float(getattr(raw, "end", start) or start))
        avg_logprob = getattr(raw, "avg_logprob", None)
        no_speech = getattr(raw, "no_speech_prob", None)
        word_probs = [
            float(word.probability) for word in words if word.probability is not None
        ]
        # Script first: a decode can score well and still be in a language this
        # product does not handle, which is exactly what the 23 segments of
        # pseudo-Gurmukhi looked like.
        reason = "script" if foreign_script_chars(text) else confidence_reason(
            float(avg_logprob) if avg_logprob is not None else None,
            float(no_speech) if no_speech is not None else None,
            word_probs,
            low_confidence_logprob=low_confidence_logprob,
            low_confidence_no_speech=no_speech_threshold,
            mean_word_prob=mean_word_prob,
            word_prob=word_prob,
            word_share=word_share,
        )
        segments.append(
            TranscriptSegment(
                segment_id=f"{segment_prefix}{index:04d}",
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                avg_logprob=float(avg_logprob) if avg_logprob is not None else None,
                no_speech_prob=float(no_speech) if no_speech is not None else None,
                compression_ratio=getattr(raw, "compression_ratio", None),
                low_confidence=reason is not None,
                confidence_reason=reason,
                words=words,
            )
        )
    return segments


def choose_language(
    probabilities: Mapping[str, float], candidates: Sequence[str]
) -> str | None:
    """Best language inside the product scope, or ``None`` when absent.

    Whisper reports a probability for every language it knows. The pipeline
    only accepts Urdu and English, so a confident "pa" must not win: the best
    in-scope candidate is chosen instead. A zero score means neither candidate
    was scored at all, and the caller keeps the model default.
    """
    scores = {code: float(probabilities.get(code, 0.0) or 0.0) for code in candidates}
    if not scores:
        return None
    best = max(scores, key=lambda code: scores[code])
    return best if scores[best] > 0.0 else None


def language_scores(
    model: object,
    samples: object,
    sample_rate: int,
    *,
    windows: int = 4,
    window_s: float = 30.0,
    min_rms: float = 5e-3,
) -> dict[str, float]:
    """Mean Whisper language probability per code, over several speech windows.

    ``transcribe`` detects the language from the **first** 30 s of the audio it
    is given, and faster-whisper 1.0.3 has no ``detect_language`` helper at all
    (the dead call in this module was silently returning ``None``). On this test
    clip the first 30 s are the intro and its music, so the file was detected as
    Urdu and every window was decoded in the wrong language. CTranslate2 does
    expose the language head, so it is run here on windows spread over the file
    and the probabilities are averaged.

    Returns an empty dict when the model cannot score languages.
    """
    import numpy as np

    try:
        import ctranslate2
    except ImportError:  # pragma: no cover - optional dependency
        return {}

    backend = getattr(model, "model", None)
    extractor = getattr(model, "feature_extractor", None)
    if backend is None or extractor is None or not hasattr(backend, "detect_language"):
        return {}

    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0 or sample_rate <= 0:
        return {}
    duration_s = signal.size / float(sample_rate)
    step = max(window_s, duration_s / max(windows, 1))
    starts = [
        min(index * step, max(0.0, duration_s - window_s)) for index in range(max(windows, 1))
    ]

    totals: dict[str, float] = {}
    used = 0
    for start in starts:
        chunk = signal[int(start * sample_rate) : int((start + window_s) * sample_rate)]
        if chunk.size < int(0.5 * sample_rate):
            continue
        if float(np.sqrt(np.mean(chunk**2))) < min_rms:
            # Silence and the music bed vote for nothing; the old single pass
            # took exactly this vote and got Urdu from it.
            continue
        features = extractor(chunk)
        array = features["input_features"] if isinstance(features, dict) else features
        array = np.asarray(array, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != 128:
            return {}
        array = array[:, :3000]
        if array.shape[1] < 3000:
            array = np.pad(array, ((0, 0), (0, 3000 - array.shape[1])))
        try:
            result = backend.detect_language(
                ctranslate2.StorageView.from_array(
                    np.ascontiguousarray(array[np.newaxis].astype(np.float32))
                )
            )
        except Exception:  # noqa: BLE001 - detection must never fail a job
            return {}
        for token, probability in result[0]:
            code = str(token).strip("<|>")
            if not code or code.startswith("|"):
                continue
            totals[code] = totals.get(code, 0.0) + float(probability)
        used += 1
    if not used:
        return {}
    return {code: value / used for code, value in totals.items()}


def detect_track_language(
    model: object, samples: object, sample_rate: int, candidates: Sequence[str]
) -> str | None:
    """Best in-scope language for a block of speech, or ``None``.

    Uses the multi-window scores when the model exposes CTranslate2's language
    head. An ONNX wrapper may have its own ``detect_language(path)``, so that is
    kept as a fallback for the experimental runtime.
    """
    scores = language_scores(model, samples, sample_rate)
    if scores:
        return choose_language(scores, candidates)

    detect = getattr(model, "detect_language", None)
    if detect is None:
        return None
    import tempfile

    import numpy as np

    from src.utils import audio as _audio

    path = str(Path(tempfile.mkdtemp(prefix="asr-lang-")) / "detect.wav")
    try:
        _audio.write_wav(path, np.asarray(samples, dtype=np.float32), sample_rate)
    except Exception:  # noqa: BLE001 - detection is an optimisation, not a gate
        return None
    try:
        result = detect(path)
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:  # pragma: no cover - best effort
            pass
    # faster-whisper 1.x: (language, probability, all_probabilities)
    if isinstance(result, tuple):
        if len(result) >= 3 and isinstance(result[2], dict):
            return choose_language(result[2], candidates)
        if result and isinstance(result[0], str):
            return result[0] if result[0] in candidates else None
        return None
    return result if isinstance(result, str) and result in candidates else None


def speaker_ranges(
    turns: Iterable[Any],
    speaker_id: str,
    duration_s: float,
    *,
    pad_s: float = 0.15,
    min_range_s: float = 0.2,
    merge_gap_s: float = 0.0,
) -> list[tuple[float, float]]:
    """The spans of one speaker's track that actually hold their speech.

    Pads each turn so a word clipped by the diarizer's boundary is still
    decodable, merges the padded spans (bridging pauses up to ``merge_gap_s``),
    and drops crumbs. Times are absolute file time, because the assembled track
    keeps the meeting timeline.
    """
    spans = [
        (max(0.0, float(turn.start) - pad_s), min(duration_s, float(turn.end) + pad_s))
        for turn in turns
        if getattr(turn, "speaker_id", None) == speaker_id
    ]
    return [
        (round(start, 3), round(end, 3))
        for start, end in intervals.merge(spans, gap=merge_gap_s)
        if end - start >= min_range_s - 1e-9
    ]


def condense(
    samples: object,
    sample_rate: int,
    ranges: Sequence[tuple[float, float]],
    *,
    fade_ms: float = 8.0,
) -> tuple[object, list[tuple[float, float, float]]]:
    """Splice only the speaker's speech into one short signal.

    ``clip_timestamps`` looks like it should be cheap, but faster-whisper pads
    every decode start to a full 30 s window and runs the alignment pass again
    for each of them, so N short ranges cost N full windows. On this clip that
    made ASR slower than decoding the whole track. Splicing removes the silence
    instead: one decode, and the timeline is rebuilt from the returned table.

    Returns the condensed samples and a mapping of
    ``(condensed_start_s, duration_s, original_start_s)`` per spliced chunk.
    """
    import numpy as np

    from src.utils import audio

    pieces: list[object] = []
    table: list[tuple[float, float, float]] = []
    cursor = 0.0
    for start, end in ranges:
        clip = audio.slice_samples(samples, sample_rate, start, end)  # type: ignore[arg-type]
        if clip.size == 0:
            continue
        clip = audio.apply_edge_fade(clip, sample_rate, fade_ms)
        duration = clip.size / float(sample_rate)
        table.append((round(cursor, 3), round(duration, 3), float(start)))
        pieces.append(clip)
        cursor += duration
    if not pieces:
        return np.zeros(0, dtype=np.float32), []
    return np.concatenate(pieces), table


def _chunk_at(
    seconds: float, table: Sequence[tuple[float, float, float]]
) -> tuple[float, float, float]:
    """The condensed chunk that holds ``seconds`` (the last one when past the end)."""
    for condensed_start, duration, original_start in table:
        if condensed_start <= seconds < condensed_start + duration:
            return condensed_start, duration, original_start
    return table[-1]


def to_absolute(seconds: float, table: Sequence[tuple[float, float, float]]) -> float:
    """Map a condensed-timeline second back to absolute file time."""
    if not table:
        return seconds
    condensed_start, duration, original_start = _chunk_at(seconds, table)
    # Past the last chunk: clamp into it instead of reporting time that does
    # not exist in the source file.
    return original_start + min(max(seconds - condensed_start, 0.0), duration)


def shift_segments(
    segments: Sequence[TranscriptSegment],
    table: Sequence[tuple[float, float, float]],
) -> list[TranscriptSegment]:
    """Rewrite condensed-timeline segments and words into absolute file time."""
    if not table:
        return list(segments)
    shifted: list[TranscriptSegment] = []
    for segment in segments:
        start = to_absolute(segment.start, table)
        # A segment that the decoder reports across several spliced chunks must
        # not span the silence *between* them: mapping its end independently
        # stretched one segment from 20.5 s to 125.3 s. Clamp the end to the
        # chunk that holds the start.
        _, chunk_len, chunk_origin = _chunk_at(segment.start, table)
        end = min(max(start, to_absolute(segment.end, table)), chunk_origin + chunk_len)
        end = max(start, end)
        words = [
            word.model_copy(
                update={
                    "start": round(min(to_absolute(word.start, table), end), 3),
                    "end": round(
                        min(
                            max(to_absolute(word.start, table), to_absolute(word.end, table)),
                            end,
                        ),
                        3,
                    ),
                }
            )
            for word in segment.words
        ]
        shifted.append(
            segment.model_copy(
                update={"start": round(start, 3), "end": round(end, 3), "words": words}
            )
        )
    return shifted


def accepts_parameter(callable_: object, name: str) -> bool:
    """True when ``callable_`` takes ``name`` (explicitly or via ``**kwargs``)."""
    try:
        parameters = inspect.signature(callable_).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def transcribe_track(
    model: object,
    path: str,
    *,
    kwargs: dict[str, Any],
    segment_prefix: str,
    low_confidence_logprob: float,
    no_speech_threshold: float | None,
    mean_word_prob: float = 0.0,
    word_prob: float = 0.0,
    word_share: float = 0.0,
) -> tuple[list[TranscriptSegment], str | None]:
    """Decode exactly the audio it is given, reporting that audio's own clock.

    When the input is a condensed splice the returned times are condensed
    seconds: ``shift_segments`` is what puts them back on the meeting timeline.
    Shifting here as well would double-count the offset.
    """
    raw_segments, info = model.transcribe(path, **kwargs)  # type: ignore[attr-defined]
    segments = build_segments(
        raw_segments,
        low_confidence_logprob=low_confidence_logprob,
        no_speech_threshold=no_speech_threshold,
        mean_word_prob=mean_word_prob,
        word_prob=word_prob,
        word_share=word_share,
        segment_prefix=segment_prefix,
    )
    language = getattr(info, "language", None)
    return segments, str(language) if language else None


class TranscribeStage(BaseStage):
    name = StageName.TRANSCRIBE
    artifact_name = "raw_transcript.json"
    heavy_models = ("whisper", "whisper_rescue")
    requires_gpu = False

    def execute(self) -> RawTranscript:
        settings = self.ctx.settings
        cfg = settings.asr
        manifest = self.ctx.load_artifact("tracks.json", TrackManifest)
        if not manifest.tracks:
            raise StageError("no speaker tracks to transcribe")
        if cfg.provider == "audio_llm":
            return self._audio_llm_transcript(manifest)

        hotwords, prompt = load_hotwords(cfg.hotwords_file, cfg.initial_prompt_max_chars)
        self.metrics["hotwords"] = float(len(hotwords))
        diarization = self.ctx.load_artifact("diarization.json", DiarizationResult)
        model = self.load_model("whisper", self._build_model, hint=_WHISPER_HINT)

        tracks: list[SpeakerTranscript] = []
        detected_languages: set[str] = set()
        total_ranges = 0
        condensed_tracks = 0
        for track in manifest.tracks:
            ranges = (
                speaker_ranges(
                    diarization.turns,
                    track.speaker_id,
                    manifest.duration_s,
                    pad_s=cfg.range_pad_s,
                    min_range_s=cfg.min_range_s,
                    merge_gap_s=cfg.range_merge_gap_s,
                )
                if cfg.use_turn_ranges
                else []
            )
            total_ranges += len(ranges)
            audio_path = str(track.path)
            table: list[tuple[float, float, float]] = []
            condensed: object | None = None
            rate = 0
            if cfg.use_turn_ranges:
                if not ranges:
                    self.warn(
                        f"{track.speaker_id} has no diarized turn; track left untranscribed"
                    )
                    tracks.append(
                        SpeakerTranscript(
                            speaker_id=track.speaker_id,
                            audio_path=track.path,
                            language=None,
                            segments=[],
                            mean_logprob=None,
                            low_confidence_segments=0,
                        )
                    )
                    continue
                samples, rate = audio.read_wav(track.path)
                condensed, table = condense(samples, rate, ranges)
                if condensed.size == 0:
                    self.warn(f"{track.speaker_id} condensed to empty audio; skipped")
                    continue
                audio_path = str(self.ctx.path("work", f"{track.speaker_id}_speech.wav"))
                audio.write_wav(audio_path, condensed, rate)
                condensed_tracks += 1
            # Detect on the speech itself, inside the product's scope. The old
            # call passed a path to a method faster-whisper 1.0.3 does not have,
            # so it always returned None and Whisper fell back to the first 30 s
            # of the file - the music intro - for every track.
            if cfg.language:
                block_language = cfg.language
            else:
                if condensed is not None:
                    detect_samples = condensed
                else:
                    detect_samples, rate = audio.read_wav(track.path)
                block_language = detect_track_language(
                    model, detect_samples, rate, cfg.language_candidates
                )
            segments, language = transcribe_track(
                model,
                audio_path,
                kwargs=self._transcribe_kwargs(prompt, model, language=block_language),
                segment_prefix=f"{track.speaker_id}-",
                low_confidence_logprob=cfg.low_confidence_logprob,
                # The decoder threshold is None (keep every window); this is
                # the separate flag threshold, or no_speech_prob would never be
                # able to report anything.
                no_speech_threshold=cfg.low_confidence_no_speech_prob,
                mean_word_prob=cfg.low_confidence_mean_word_prob,
                word_prob=cfg.low_confidence_word_prob,
                word_share=cfg.low_confidence_word_share,
            )
            if table:
                segments = shift_segments(segments, table)
                Path(audio_path).unlink(missing_ok=True)
            if language:
                detected_languages.add(language)
            logprobs = [seg.avg_logprob for seg in segments if seg.avg_logprob is not None]
            flagged = sum(1 for seg in segments if seg.low_confidence)
            tracks.append(
                SpeakerTranscript(
                    speaker_id=track.speaker_id,
                    audio_path=track.path,
                    language=language,
                    segments=segments,
                    mean_logprob=round(sum(logprobs) / len(logprobs), 4) if logprobs else None,
                    low_confidence_segments=flagged,
                )
            )
            self.log.info(
                "asr.track_done",
                speaker=track.speaker_id,
                segments=len(segments),
                flagged=flagged,
                language=language,
                ranges=len(ranges),
            )

        self.unload_model("whisper")
        # Batched rescue runs only after the primary model is gone: one Whisper
        # in RAM at a time, which is the whole point of the lease.
        rescued = self._rescue(tracks)
        # Recompute after the rescue: the per-track counter was filled before
        # the second pass and would report segments that are no longer flagged.
        for track in tracks:
            track.low_confidence_segments = sum(
                1 for segment in track.segments if segment.low_confidence
            )
        flagged_total = sum(track.low_confidence_segments for track in tracks)
        reason_counts = Counter(
            segment.confidence_reason
            for track in tracks
            for segment in track.segments
            if segment.low_confidence and segment.confidence_reason
        )
        empty = [track.speaker_id for track in tracks if not track.segments]
        if empty:
            self.warn(f"no speech recognised for {empty}")
        if flagged_total:
            detail = ", ".join(
                f"{name}={count}" for name, count in sorted(reason_counts.items())
            )
            self.warn(
                f"{flagged_total} segment(s) failed the confidence check ({detail}); "
                "kept verbatim and flagged"
            )
            self.metrics.update(
                {f"low_confidence_{name}": float(count) for name, count in reason_counts.items()}
            )
        self.metrics.update(
            tracks=float(len(tracks)),
            segments=float(sum(len(track.segments) for track in tracks)),
            low_confidence_segments=float(flagged_total),
            rescued_segments=float(rescued),
            languages=float(len(detected_languages)),
            turn_ranges=float(total_ranges),
            condensed_tracks=float(condensed_tracks),
            asr_onnx=1.0 if cfg.runtime == "onnx" else 0.0,
        )
        return RawTranscript(
            audio_path=manifest.tracks[0].path,
            duration_s=manifest.duration_s,
            asr_model=cfg.model_size,
            compute_type=cfg.compute_type,
            language=next(iter(detected_languages)) if len(detected_languages) == 1 else None,
            hotwords=hotwords,
            initial_prompt=prompt,
            tracks=tracks,
            warnings=list(self.warnings),
        )

    def _audio_llm_transcript(self, manifest: TrackManifest) -> RawTranscript:
        """Stage 6 with an audio model instead of Whisper.

        The audio model sees the speaker's own turn windows only, cut on pauses
        (never fixed 30 s boundaries), and the diarized range is the timestamp
        it reports: this path has no word times and no confidence score. It
        exists as an alternative provider, not as a replacement, and
        ``AI_ASR__PROVIDER=whisper`` is the default.
        """
        from src.llm.prompts import merge_glossary

        cfg = self.ctx.settings.asr
        diarization = self.ctx.load_artifact("diarization.json", DiarizationResult)
        language = cfg.audio_llm_language or cfg.language
        glossary = merge_glossary(cfg.domain_glossary)
        transcriber = AudioLLMTranscriber(
            cfg.audio_llm_base_url,
            cfg.audio_llm_model,
            language=language,
            mode=cfg.audio_llm_mode,
            prompt=cfg.audio_llm_prompt or None,
            glossary=glossary,
            temperature=cfg.audio_llm_temperature,
            max_tokens=cfg.audio_llm_max_tokens,
            reasoning_effort=cfg.audio_llm_reasoning_effort,
            timeout_s=cfg.audio_llm_timeout_s,
            frequency_penalty=cfg.audio_llm_frequency_penalty,
            presence_penalty=cfg.audio_llm_presence_penalty,
            repeat_penalty=cfg.audio_llm_repeat_penalty,
            repeat_last_n=cfg.audio_llm_repeat_last_n,
            top_p=cfg.audio_llm_top_p,
            tokens_per_second=cfg.audio_llm_tokens_per_second,
            max_tokens_floor=cfg.audio_llm_max_tokens_floor,
        )
        # Fail fast with the real reason (server down / still loading) before
        # spending minutes of CPU on the first clip.
        try:
            transcriber.health_check()
        except AudioLLMError as exc:
            self.log.error(
                "asr.audio_llm_unavailable",
                base_url=cfg.audio_llm_base_url,
                model=cfg.audio_llm_model,
                error=str(exc),
            )
            raise StageError(f"audio model server check failed: {exc}") from exc
        tracks: list[SpeakerTranscript] = []
        clips = 0
        for track in manifest.tracks:
            ranges = speaker_ranges(
                diarization.turns,
                track.speaker_id,
                manifest.duration_s,
                pad_s=cfg.range_pad_s,
                min_range_s=cfg.min_range_s,
                merge_gap_s=cfg.audio_llm_merge_gap_s,
            )
            if not ranges:
                self.warn(
                    f"{track.speaker_id} has no diarized turn; track left untranscribed"
                )
                tracks.append(
                    SpeakerTranscript(
                        speaker_id=track.speaker_id,
                        audio_path=track.path,
                        language=None,
                        segments=[],
                        mean_logprob=None,
                        low_confidence_segments=0,
                    )
                )
                continue
            try:
                segments, sent = transcribe_ranges(
                    track.path,
                    ranges,
                    transcriber,
                    segment_prefix=f"{track.speaker_id}-llm",
                    max_clip_s=cfg.audio_llm_max_clip_s,
                    min_range_s=cfg.min_range_s,
                    work_dir=self.ctx.path("_llm_clips"),
                    target_min_s=cfg.audio_llm_chunk_target_min_s,
                    target_max_s=cfg.audio_llm_chunk_target_max_s,
                    soft_max_s=cfg.audio_llm_chunk_soft_max_s,
                    hard_max_s=cfg.audio_llm_chunk_hard_max_s,
                    edge_pad_s=cfg.audio_llm_chunk_edge_pad_s,
                    min_clip_s=cfg.audio_llm_min_clip_s,
                    min_voiced_fraction=cfg.audio_llm_min_voiced_fraction,
                    min_median_dbfs=cfg.audio_llm_min_median_dbfs,
                )
            except AudioLLMError as exc:
                self.log.error(
                    "asr.audio_llm_failed",
                    base_url=cfg.audio_llm_base_url,
                    model=cfg.audio_llm_model,
                    error=str(exc),
                )
                raise StageError(
                    f"audio model {cfg.audio_llm_model} failed: {exc}"
                ) from exc
            clips += sent
            flagged_count = sum(1 for segment in segments if segment.low_confidence)
            tracks.append(
                SpeakerTranscript(
                    speaker_id=track.speaker_id,
                    audio_path=track.path,
                    language=language,
                    segments=segments,
                    mean_logprob=None,
                    low_confidence_segments=flagged_count,
                )
            )
            self.log.info(
                "asr.audio_llm_track_done",
                speaker=track.speaker_id,
                segments=len(segments),
                clips=sent,
                model=cfg.audio_llm_model,
            )
        empty = [track.speaker_id for track in tracks if not track.segments]
        if empty:
            self.warn(f"no speech recognised for {empty}")
        all_segments = [segment for track in tracks for segment in track.segments]
        flagged_segments = [segment for segment in all_segments if segment.low_confidence]
        flag_reasons: dict[str, int] = {}
        for segment in flagged_segments:
            for token in (segment.confidence_reason or "unknown").split(","):
                flag_reasons[token] = flag_reasons.get(token, 0) + 1
        gated = int(transcriber.stats.get("clips_gated", 0.0))
        if gated:
            detail = ", ".join(
                f"{key.removeprefix('gated_')}={int(value)}"
                for key, value in sorted(transcriber.stats.items())
                if key.startswith("gated_") and value > 0
            )
            self.warn(
                f"{gated} clip(s) were gated before the model call ({detail or 'short/silent'})"
            )
        if flagged_segments:
            detail = ", ".join(f"{name}={count}" for name, count in sorted(flag_reasons.items()))
            self.warn(
                f"{len(flagged_segments)} segment(s) failed the audio-LLM output check "
                f"({detail}); kept verbatim and flagged"
            )
        self.metrics.update(
            tracks=float(len(tracks)),
            segments=float(len(all_segments)),
            clips=float(clips),
            audio_s=round(transcriber.stats["audio_s"], 1),
            clips_gated=float(gated),
            clips_flagged=float(len(flagged_segments)),
            low_confidence_segments=float(len(flagged_segments)),
            audio_llm=1.0,
            glossary_terms=float(len(glossary)),
        )
        self.metrics.update(
            {f"low_confidence_{name}": float(count) for name, count in sorted(flag_reasons.items())}
        )
        if transcriber.stats["wall_s"] > 0:
            self.metrics["audio_llm_real_time_factor"] = round(
                transcriber.stats["audio_s"] / transcriber.stats["wall_s"], 2
            )
        return RawTranscript(
            audio_path=manifest.tracks[0].path,
            duration_s=manifest.duration_s,
            asr_model=f"audio_llm:{cfg.audio_llm_model}",
            compute_type="remote",
            language=language,
            tracks=tracks,
            warnings=list(self.warnings),
        )

    # -- helpers ------------------------------------------------------------
    def _model_source(self, rescue: bool = False) -> object:
        cfg = self.ctx.settings.asr
        if rescue:
            if cfg.rescue_model_dir is not None:
                return str(cfg.rescue_model_dir)
            return cfg.model_size
        if cfg.model_dir is not None:
            return str(cfg.model_dir)
        return cfg.model_size

    def _build_model(self) -> object:
        cfg = self.ctx.settings.asr
        if cfg.runtime == "onnx":
            try:
                from src.runtime.whisper_onnx import OnnxWhisperModel
            except ImportError as exc:
                raise StageDependencyError(f"onnx ASR runtime unavailable: {exc}. {_ONNX_HINT}") from exc
            source = cfg.model_dir or self.ctx.settings.model_path("asr/whisper-large-v3-urdu")
            return OnnxWhisperModel(
                source,
                threads=self.ctx.settings.cpu_threads,
                onnx_dir=self.ctx.settings.onnx_root,
            )
        faster_whisper = optional_import("faster_whisper", _WHISPER_HINT)
        kwargs: dict[str, Any] = {
            "device": cfg.device,
            "compute_type": cfg.compute_type,
            "local_files_only": cfg.local_files_only,
            "num_workers": cfg.num_workers,
            "cpu_threads": cfg.cpu_threads,
        }
        source = self._model_source()
        if isinstance(source, str) and Path(source).is_dir():
            # A local snapshot needs no download cache, and /models is read-only.
            return faster_whisper.WhisperModel(source, **kwargs)
        cache = cfg.download_root or (self.ctx.settings.model_cache_dir / "whisper")
        Path(cache).mkdir(parents=True, exist_ok=True)
        return faster_whisper.WhisperModel(
            source, download_root=str(cache), **kwargs
        )

    def _build_rescue_model(self) -> object:
        cfg = self.ctx.settings.asr
        faster_whisper = optional_import("faster_whisper", _WHISPER_HINT)
        source = self._model_source(rescue=True)
        kwargs: dict[str, Any] = {
            "device": cfg.device,
            "compute_type": cfg.compute_type,
            "local_files_only": cfg.local_files_only,
            "num_workers": 1,
            "cpu_threads": cfg.cpu_threads,
        }
        if isinstance(source, str) and Path(source).is_dir():
            return faster_whisper.WhisperModel(source, **kwargs)
        cache = cfg.download_root or (self.ctx.settings.model_cache_dir / "whisper")
        Path(cache).mkdir(parents=True, exist_ok=True)
        return faster_whisper.WhisperModel(source, download_root=str(cache), **kwargs)

    def _rescue(self, tracks: list[SpeakerTranscript]) -> int:
        """Second pass, flagged segments only, after the primary model unloads."""
        cfg = self.ctx.settings.asr
        pending = [
            (track_index, segment_index, segment)
            for track_index, track in enumerate(tracks)
            for segment_index, segment in enumerate(track.segments)
            if segment.low_confidence
        ]
        self.metrics["rescue_attempted"] = float(len(pending)) if cfg.rescue_enabled else 0.0
        if not cfg.rescue_enabled or not pending:
            return 0

        model = self.load_model("whisper_rescue", self._build_rescue_model, hint=_WHISPER_HINT)
        kept = 0
        for track_index, segment_index, segment in pending:
            track = tracks[track_index]
            # Second pass in the language that turned block was decoded in.
            # Decoding every flagged segment as English was why 34 attempts
            # produced 0 kept segments: Urdu/Hindi speech read as English is
            # garbage no matter which model decodes it.
            language = (
                track.language
                if track.language in cfg.language_candidates
                else (cfg.language or None)
            )
            samples, rate = audio.read_wav(track.audio_path)
            clip = audio.slice_samples(samples, rate, segment.start, segment.end)
            if clip.size < int(0.2 * rate):
                continue
            clip_path = self.ctx.path(
                "work", f"_rescue_{track.speaker_id}_{segment_index:04d}.wav"
            )
            audio.write_wav(clip_path, clip, rate)
            try:
                candidates, _language = transcribe_track(
                    model,
                    str(clip_path),
                    kwargs=self._transcribe_kwargs(None, model, language=language),
                    segment_prefix=f"{track.speaker_id}-r",
                    low_confidence_logprob=cfg.low_confidence_logprob,
                    no_speech_threshold=cfg.low_confidence_no_speech_prob,
                    mean_word_prob=cfg.low_confidence_mean_word_prob,
                    word_prob=cfg.low_confidence_word_prob,
                    word_share=cfg.low_confidence_word_share,
                )
            except Exception as exc:  # noqa: BLE001 - rescue must never fail the job
                self.warn(f"rescue decode failed for {segment.segment_id}: {exc}")
                continue
            finally:
                Path(clip_path).unlink(missing_ok=True)

            best = max(
                (item for item in candidates if item.text),
                key=lambda item: item.avg_logprob if item.avg_logprob is not None else -9.0,
                default=None,
            )
            if best is None or best.low_confidence:
                continue
            old = segment.avg_logprob if segment.avg_logprob is not None else -9.0
            new = best.avg_logprob if best.avg_logprob is not None else -9.0
            if new <= old:
                continue
            track.segments[segment_index] = best.model_copy(
                update={"segment_id": segment.segment_id, "start": segment.start, "end": segment.end}
            )
            kept += 1
        self.unload_model("whisper_rescue")
        self.metrics["rescue_kept"] = float(kept)
        if kept:
            # A successful rescue is an improvement, not a degraded stage.
            self.log.info(
                "asr.rescued",
                segments=kept,
                model=str(cfg.rescue_model_dir or cfg.model_size),
            )
        return kept

    def _transcribe_kwargs(
        self, prompt: str | None, model: object | None = None, *, language: str | None = None
    ) -> dict[str, Any]:
        cfg = self.ctx.settings.asr
        kwargs: dict[str, Any] = {
            "task": cfg.task,
            "beam_size": cfg.beam_size,
            # Single decode attempt: the default temperature ladder retries a
            # failing decode at 0.2 ... 1.0 with a full beam search each time.
            "temperature": cfg.temperature,
            # Anti-loop guards; a repeated phrase over the background video cost
            # minutes per window and produced no usable text.
            "no_repeat_ngram_size": cfg.no_repeat_ngram_size,
            "repetition_penalty": cfg.repetition_penalty,
            "word_timestamps": cfg.word_timestamps,
            "vad_filter": cfg.vad_filter,
            "vad_parameters": {"min_silence_duration_ms": 300},
            "condition_on_previous_text": cfg.condition_on_previous_text,
            # Keeping every decode (log_prob_threshold=None) was worse than
            # losing speech: over music Whisper emitted invented vocabulary at
            # avg_logprob -3.98 and segments longer than the file itself.
            "log_prob_threshold": cfg.log_prob_threshold,
            "no_speech_threshold": cfg.no_speech_threshold,
            # Cuts repetition loops ("if you leave too" x9) on sparse tracks.
            "compression_ratio_threshold": cfg.compression_ratio_threshold,
        }
        # faster-whisper dropped the ``multilingual`` keyword in 1.0.x; only
        # pass it when the installed transcribe() actually accepts it.
        transcribe = getattr(model, "transcribe", None) if model is not None else None
        if transcribe is None:
            try:
                from faster_whisper import WhisperModel as _WhisperModel

                transcribe = _WhisperModel.transcribe
            except Exception:  # pragma: no cover - optional dependency
                transcribe = None
        if transcribe is not None:
            try:
                if "multilingual" in inspect.signature(transcribe).parameters:
                    kwargs["multilingual"] = cfg.multilingual
            except (TypeError, ValueError):
                pass
        chosen = language if language is not None else cfg.language
        if chosen:
            kwargs["language"] = chosen
        if prompt:
            kwargs["initial_prompt"] = prompt
        return kwargs
