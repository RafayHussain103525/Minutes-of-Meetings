"""Stage 6 alternative - transcription through a local audio LLM.

llama-server (``llama.cpp``) and Ollama 0.40+ both serve an OpenAI-style
``/v1/chat/completions`` route for audio models (``Qwen3-Omni-30B-A3B`` with an
audio ``mmproj``, or Ollama's ``gemma4:e4b``). This module is the client for
that route plus the clip loop that turns one speaker track into segments.

Why it exists: the pipeline already cuts each speaker's speech into turn ranges
before Stage 6 decodes it, so an audio model can be dropped in without touching
any other stage. What this path cannot give back is word timestamps, a
log-probability, or a language probability - the audio model returns text only
(:class:`src.schemas.transcript.TranscriptSegment` keeps ``avg_logprob``,
``no_speech_prob`` and the word list ``None``/empty for that reason). Segment
times come from the diarized range that was sent, not from the model.

Two request shapes, one switch (``AI_ASR__AUDIO_LLM_MODE``):

* ``chat`` - ``/v1/chat/completions`` with the clip as base64 ``input_audio``
  and the verbatim Roman-Urdu system prompt. Measured on the same Urdu clips,
  this is the route that answers in readable Roman letters.
* ``transcriptions`` - OpenAI-compatible multipart, native script back.

Long speaker turns are cut at pauses (Silero VAD gaps when available, else the
lowest-energy frame in the target window), never on fixed 30 s boundaries.
Every clip stays strictly under 30 s: ``llama.cpp`` clips the incomplete audio
tail past 30 s.
"""

from __future__ import annotations

import base64
import math
import re
import time
import wave
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse, urlunparse

import httpx

from src.llm.prompts import (
    DEFAULT_TRANSCRIBE_INSTRUCTION,
    build_transcribe_system,
)
from src.schemas.transcript import TranscriptSegment
from src.utils import audio
from src.utils.logging import get_logger
from src.utils.romanise import to_roman

log = get_logger(__name__)


class AudioLLMError(RuntimeError):
    """The audio model could not transcribe the clip."""


def split_long_ranges(
    ranges: Sequence[tuple[float, float]], max_clip_s: float
) -> list[tuple[float, float]]:
    """Cut every range into windows of at most ``max_clip_s`` seconds.

    Kept for callers that have no audio samples. :func:`plan_pause_aware_clips`
    is the pause-aware replacement used by :func:`transcribe_ranges`.
    """
    if max_clip_s <= 0:
        return list(ranges)
    windows: list[tuple[float, float]] = []
    for start, end in ranges:
        cursor = float(start)
        while cursor < float(end) - 1e-6:
            stop = min(float(end), cursor + max_clip_s)
            if stop - cursor >= 0.05:
                windows.append((round(cursor, 3), round(stop, 3)))
            cursor = stop
    return windows


# ---------------------------------------------------------------------------
# Pause-aware chunking
# ---------------------------------------------------------------------------
_FRAME_S = 0.02
_HOP_S = 0.01
_SILENCE_DB = -35.0
_MIN_SILENCE_S = 0.12


def _frame_energies(
    samples: Any, rate: int, start: float, end: float
) -> tuple[list[float], list[float]]:
    """Short-window RMS energy (dBFS) over ``[start, end]``, with frame centres."""
    import numpy as np

    first = max(0, int(round(start * rate)))
    last = min(int(samples.shape[0]), int(round(end * rate)))
    if last <= first:
        return [], []
    frame = max(1, int(round(_FRAME_S * rate)))
    hop = max(1, int(round(_HOP_S * rate)))
    signal = np.asarray(samples[first:last], dtype=np.float32)
    centres: list[float] = []
    levels: list[float] = []
    for offset in range(0, max(1, signal.size - frame + 1), hop):
        chunk = signal[offset : offset + frame]
        if chunk.size == 0:
            break
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        level = -120.0 if rms <= 1e-9 else max(-120.0, 20.0 * math.log10(rms))
        centres.append(start + (offset + chunk.size / 2.0) / float(rate))
        levels.append(level)
    return centres, levels


def _lowest_energy_cut(
    samples: Any, rate: int, lo: float, hi: float
) -> float:
    """Centre of the lowest-energy (quietest) 20 ms frame inside ``[lo, hi]``."""
    centres, levels = _frame_energies(samples, rate, lo, hi)
    if not centres:
        return (lo + hi) / 2.0
    best = min(range(len(levels)), key=lambda index: levels[index])
    return centres[best]


def _longest_silence_cut(
    samples: Any,
    rate: int,
    lo: float,
    hi: float,
    *,
    threshold_db: float = _SILENCE_DB,
    min_silence_s: float = _MIN_SILENCE_S,
) -> tuple[float, float] | None:
    """Longest quiet run in ``[lo, hi]`` as ``(centre, adjusted_end)``.

    ``adjusted_end`` is the split point moved ``edge_pad_s`` into the silence
    (the caller clamps the padding), so a clip ends after the last word and the
    next clip starts in silence instead of on the first phoneme. Returns
    ``None`` when the window holds no long-enough pause.
    """
    centres, levels = _frame_energies(samples, rate, lo, hi)
    if not centres:
        return None
    step = _HOP_S
    run_start: float | None = None
    run_end: float | None = None
    best_span = 0.0
    best_run: tuple[float, float] | None = None
    for centre, level in zip(centres, levels):
        if level <= threshold_db:
            if run_start is None:
                run_start = centre - step / 2.0
            run_end = centre + step / 2.0
            span = run_end - run_start
            if span > best_span:
                best_span = span
                best_run = (run_start, run_end)
        else:
            run_start = None
            run_end = None
    if best_run is None or best_span < min_silence_s:
        return None
    gap_start, gap_end = best_run
    return (gap_start + gap_end) / 2.0, gap_end


def plan_pause_aware_clips(
    samples: Any,
    rate: int,
    ranges: Sequence[tuple[float, float]],
    *,
    target_min_s: float = 18.0,
    target_max_s: float = 26.0,
    soft_max_s: float = 28.0,
    hard_max_s: float = 29.5,
    min_clip_s: float = 0.2,
    edge_pad_s: float = 0.15,
    speech_intervals: Sequence[tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Split long speaker turns on pauses instead of fixed 30 s boundaries.

    A range at or below ``soft_max_s`` is kept whole. A longer range is cut at
    the longest pause inside ``[cursor + target_min_s, cursor + target_max_s]``
    (Silero VAD speech intervals when given, else RMS energy); continuous
    speech falls back to the quietest frame in that window. Every clip stays
    below ``hard_max_s`` (< 30 s) and the trailing remainder is never dropped,
    even when it is shorter than ``target_min_s``.
    """
    if target_min_s <= 0 or target_min_s >= hard_max_s:
        target_min_s = max(0.5, min(8.0, hard_max_s / 2.0))
    target_max_s = max(target_min_s, min(target_max_s, hard_max_s - 0.5))
    soft_max_s = max(target_max_s, min(soft_max_s, hard_max_s - 0.1))
    hard_max_s = min(hard_max_s, 29.5)

    # Speech intervals, shifted relative to the range cursor in the loop.
    speech: list[tuple[float, float]] = []
    if speech_intervals:
        merged: list[list[float]] = []
        for start, end in sorted((float(a), float(b)) for a, b in speech_intervals if b > a):
            if merged and start <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        speech = [(a, b) for a, b in merged]

    clips: list[tuple[float, float]] = []
    for raw_start, raw_end in ranges:
        start, end = float(raw_start), float(raw_end)
        if end - start <= min_clip_s:
            continue
        cursor = start
        while end - cursor > hard_max_s:
            lo = cursor + target_min_s
            hi = min(cursor + target_max_s, end - min_clip_s)
            if hi <= lo:
                hi = min(cursor + soft_max_s, end - min_clip_s)
            if hi <= lo:
                break
            cut: float | None = None
            if speech:
                # Longest non-speech gap inside [lo, hi].
                gaps: list[tuple[float, float]] = []
                previous_end = lo
                for sp_start, sp_end in speech:
                    if sp_end <= lo:
                        continue
                    if sp_start >= hi:
                        break
                    gap_start = max(previous_end, lo)
                    gap_end = min(sp_start, hi)
                    if gap_end - gap_start >= _MIN_SILENCE_S:
                        gaps.append((gap_start, gap_end))
                    previous_end = max(previous_end, sp_end)
                if previous_end < hi and hi - previous_end >= _MIN_SILENCE_S:
                    gaps.append((previous_end, hi))
                if gaps:
                    gap_start, gap_end = max(gaps, key=lambda g: g[1] - g[0])
                    midpoint = (gap_start + gap_end) / 2.0
                    # 0.15 s edge padding into the pause where it exists.
                    cut = min(midpoint + edge_pad_s, gap_end)
            if cut is None:
                found = _longest_silence_cut(samples, rate, lo, hi)
                if found is not None:
                    midpoint, gap_end = found
                    cut = min(midpoint + edge_pad_s, gap_end)
                else:
                    cut = _lowest_energy_cut(samples, rate, lo, hi)
            cut = min(max(cut, cursor + min_clip_s), end - min_clip_s)
            if cut - cursor <= min_clip_s or end - cut <= min_clip_s:
                break
            clips.append((round(cursor, 3), round(cut, 3)))
            cursor = cut
        if end - cursor > 0.02:
            clips.append((round(cursor, 3), round(end, 3)))
    return clips


DEFAULT_CHAT_PROMPT = DEFAULT_TRANSCRIBE_INSTRUCTION

# ---------------------------------------------------------------------------
# Output quality guards (WP2)
# ---------------------------------------------------------------------------
MAX_WORDS_PER_SECOND = 7.0
MAX_REPETITION_RATIO = 0.6
META_TEXT_RE = re.compile(
    r"(please provide the audio|the audio clip contains|i can help with|"
    r"as an ai\b|i cannot transcribe)",
    re.IGNORECASE,
)
# Previously hardcoded prompt-example terms. They are never injected into a
# prompt now; the detector keeps them so a model that still echoes them (or a
# replay of an old artifact) is flagged.
LEAKED_PROMPT_TERMS = (
    "hostinger",
    "vma",
    "virtual scribe",
    "cost effective",
    "optimal solution",
)
GLOSSARY_ECHO_MAX_DURATION_S = 3.0
SPARSE_MIN_DURATION_S = 3.5
SPARSE_MAX_WORDS = 1
_NATIVE_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\u0900-\u097F]")


def _wav_duration_s(path: Path) -> float:
    """Duration of a WAV file from its header, without decoding samples."""
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or 0
            return handle.getnframes() / float(rate) if rate > 0 else 0.0
    except (OSError, wave.Error):
        return 0.0


def word_count(text: str) -> int:
    return len([word for word in re.split(r"\s+", (text or "").strip()) if word])


def words_per_second(text: str, duration_s: float) -> float:
    return word_count(text) / max(float(duration_s), 0.05)


def repetition_ratio(text: str) -> float:
    """Share of repeated 3-grams: 0.0 = all new, 1.0 = one repeated phrase."""
    words = [word.lower() for word in re.split(r"\s+", (text or "").strip()) if word]
    if len(words) < 3:
        return 0.0
    grams = [tuple(words[index : index + 3]) for index in range(len(words) - 2)]
    return (len(grams) - len(set(grams))) / len(grams)


def has_native_script(text: str) -> bool:
    return bool(_NATIVE_SCRIPT_RE.search(text or ""))


def assess_output(
    text: str, duration_s: float, glossary: Sequence[str] = ()
) -> list[str]:
    """Reasons an audio-LLM answer looks hallucinated (empty = plausible)."""
    reasons: list[str] = []
    if META_TEXT_RE.search(text or ""):
        reasons.append("meta_text")
    if repetition_ratio(text or "") > MAX_REPETITION_RATIO:
        reasons.append("repetition")
    if words_per_second(text or "", duration_s) > MAX_WORDS_PER_SECOND:
        reasons.append("words_per_second")
    lowered = (text or "").lower()
    terms = [str(term).strip().lower() for term in glossary if str(term).strip()]
    terms.extend(LEAKED_PROMPT_TERMS)
    if float(duration_s) < GLOSSARY_ECHO_MAX_DURATION_S:
        for term in dict.fromkeys(terms):
            if term and term in lowered:
                reasons.append("glossary_echo")
                break
    if (
        float(duration_s) >= SPARSE_MIN_DURATION_S
        and 0 < word_count(text or "") <= SPARSE_MAX_WORDS
    ):
        reasons.append("sparse_text")
    return reasons


def sanitise_output(
    text: str, duration_s: float, glossary: Sequence[str] = ()
) -> tuple[str, str | None]:
    """Flag hallucination signs and normalise native script to Roman.

    The text is never deleted: the caller keeps it verbatim and marks the
    segment low-confidence with the returned reason. Native-script answers are
    converted with the deterministic romaniser so the dialogue stays Roman.
    """
    cleaned = (text or "").strip()
    reasons = assess_output(cleaned, duration_s, glossary)
    if has_native_script(cleaned):
        cleaned = to_roman(cleaned)
    return cleaned, (",".join(reasons) if reasons else None)


class AudioLLMTranscriber:
    """Call a local audio model through an OpenAI-compatible route."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        language: str | None = None,
        mode: str = "chat",
        prompt: str | None = None,
        system_prompt: str | None = None,
        glossary: Sequence[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        reasoning_effort: str = "",
        timeout_s: float = 600.0,
        frequency_penalty: float = 0.3,
        presence_penalty: float = 0.2,
        repeat_penalty: float = 1.15,
        repeat_last_n: int = 128,
        top_p: float = 0.9,
        tokens_per_second: float = 6.0,
        max_tokens_floor: int = 16,
        http_client: httpx.Client | None = None,
    ) -> None:
        # host.docker.internal resolves to IPv6 first inside Docker and that
        # address is unroutable; the same rewrite Stage 7 uses keeps the error
        # message honest.
        from src.llm.client import ipv4_base_url

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.language = language or None
        self.mode = mode if mode in ("transcriptions", "chat") else "chat"
        self.prompt = prompt or DEFAULT_CHAT_PROMPT
        self.system_prompt = system_prompt or build_transcribe_system(glossary or [])
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.reasoning_effort = (reasoning_effort or "").strip()
        self.timeout_s = float(timeout_s)
        self.glossary = [str(term) for term in (glossary or []) if str(term).strip()]
        self.frequency_penalty = float(frequency_penalty)
        self.presence_penalty = float(presence_penalty)
        self.repeat_penalty = float(repeat_penalty)
        self.repeat_last_n = int(repeat_last_n)
        self.top_p = float(top_p)
        self.tokens_per_second = float(tokens_per_second)
        self.max_tokens_floor = int(max_tokens_floor)
        self.stats: dict[str, float] = {
            "clips": 0.0,
            "audio_s": 0.0,
            "wall_s": 0.0,
            "clips_gated": 0.0,
            "clips_flagged": 0.0,
        }
        self._client = http_client or httpx.Client(
            base_url=ipv4_base_url(self.base_url),
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    # -- health ------------------------------------------------------------
    def health_url(self) -> str:
        from src.llm.client import ipv4_base_url

        parsed = urlparse(ipv4_base_url(self.base_url))
        return urlunparse(parsed._replace(path="/health", params="", query="", fragment=""))

    def health_check(self, timeout_s: float = 10.0) -> dict[str, Any]:
        """Probe ``/health`` before a long transcription run.

        Returns the JSON body when the server answers ``{"status": "ok"}``;
        raises :class:`AudioLLMError` with a clear message when the server is
        unreachable, still loading, or reports an error.
        """
        url = self.health_url()
        try:
            response = self._client.get(url, timeout=timeout_s)
        except httpx.TransportError as exc:
            raise AudioLLMError(
                f"audio model server unreachable at {self.base_url} "
                f"(health check {url} failed: {exc})"
            ) from exc
        body: Any = response.text[:300]
        try:
            body = response.json()
        except ValueError:
            pass
        if response.status_code >= 400:
            raise AudioLLMError(
                f"audio model server at {self.base_url} is not ready "
                f"(health check returned {response.status_code}: {body!r})"
            )
        status = body.get("status") if isinstance(body, dict) else None
        if status not in (None, "ok"):
            raise AudioLLMError(
                f"audio model server at {self.base_url} reports status {status!r} "
                f"from {url}"
            )
        return body if isinstance(body, dict) else {"status": "ok"}

    # -- transcription -----------------------------------------------------
    def transcribe(self, clip_path: str | Path) -> str:
        clip_path = Path(clip_path)
        started = time.perf_counter()
        last_error: AudioLLMError | None = None
        response: httpx.Response | None = None
        # A 6-hour meeting is hundreds of clips: one transient server hiccup
        # must not fail the whole transcription stage after hours of work.
        for attempt in range(2):
            try:
                if self.mode == "chat":
                    response = self._post_chat(clip_path)
                else:
                    response = self._post_transcriptions(clip_path)
            except httpx.TransportError as exc:
                last_error = AudioLLMError(
                    f"audio model {self.model} unreachable at {self.base_url}: {exc}"
                )
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                raise last_error from exc
            if response.status_code >= 500:
                last_error = AudioLLMError(
                    f"audio model {self.model} returned {response.status_code}: "
                    f"{response.text[:300]!r}"
                )
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                raise last_error
            break
        if response is None or response.status_code >= 400:
            if last_error is not None:
                raise last_error
            code = response.status_code if response is not None else "no response"
            text = response.text[:300] if response is not None else ""
            raise AudioLLMError(
                f"audio model {self.model} returned {code}: {text!r}"
            )
        self.stats["clips"] += 1.0
        self.stats["wall_s"] += time.perf_counter() - started
        if self.mode == "chat":
            return parse_chat_body(response)
        return parse_transcript_body(response)

    def _post_transcriptions(self, clip_path: Path) -> httpx.Response:
        data: dict[str, Any] = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        with clip_path.open("rb") as handle:
            return self._client.post(
                "/v1/audio/transcriptions",
                data=data,
                files={"file": (clip_path.name, handle, "audio/wav")},
            )

    def max_tokens_for_clip(self, duration_s: float | None) -> int:
        """Per-clip answer cap: a 0.7 s sliver must not emit 512 tokens."""
        if duration_s is None or duration_s <= 0:
            return self.max_tokens
        scaled = int(round(float(duration_s) * self.tokens_per_second)) + self.max_tokens_floor
        return max(self.max_tokens_floor, min(self.max_tokens, scaled))

    def build_chat_payload(
        self, encoded_audio: str, duration_s: float | None = None
    ) -> dict[str, Any]:
        """The exact ``/v1/chat/completions`` body with base64 WAV input_audio."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": encoded_audio, "format": "wav"},
                        },
                    ],
                },
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens_for_clip(duration_s),
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
            "stream": False,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _post_chat(self, clip_path: Path) -> httpx.Response:
        encoded = base64.b64encode(clip_path.read_bytes()).decode()
        duration = _wav_duration_s(clip_path)
        return self._client.post(
            "/v1/chat/completions", json=self.build_chat_payload(encoded, duration)
        )

    def describe(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "language": self.language,
            "mode": self.mode,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
        }


def parse_chat_body(response: httpx.Response) -> str:
    """Take the answer text out of a chat completion."""
    try:
        payload = response.json()
    except ValueError as exc:
        raise AudioLLMError(f"unreadable JSON from audio model: {exc}") from exc
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AudioLLMError(f"no message in audio model answer: {payload!r}") from exc
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "").strip()


def parse_transcript_body(response: httpx.Response) -> str:
    """Take the text out of a transcription response, JSON or plain."""
    content_type = response.headers.get("content-type", "")
    if "json" in content_type:
        try:
            payload = response.json()
        except ValueError as exc:
            raise AudioLLMError(f"unreadable JSON from audio model: {exc}") from exc
        if isinstance(payload, dict):
            for key in ("text", "transcript", "content"):
                value = payload.get(key)
                if isinstance(value, str):
                    return value.strip()
            segments = payload.get("segments")
            if isinstance(segments, list):
                return " ".join(
                    str(item.get("text", "")) for item in segments if isinstance(item, dict)
                ).strip()
            raise AudioLLMError(f"no text in audio model answer: {payload!r}")
        if isinstance(payload, str):
            return payload.strip()
    return response.text.strip()


def transcribe_ranges(
    track_path: str | Path,
    ranges: Sequence[tuple[float, float]],
    transcriber: AudioLLMTranscriber,
    *,
    segment_prefix: str,
    max_clip_s: float = 30.0,
    min_range_s: float = 0.2,
    work_dir: str | Path,
    on_error: str = "raise",
    target_min_s: float = 18.0,
    target_max_s: float = 26.0,
    soft_max_s: float = 28.0,
    hard_max_s: float = 29.5,
    edge_pad_s: float = 0.15,
    speech_intervals: Sequence[tuple[float, float]] | None = None,
    min_clip_s: float = 1.5,
    min_voiced_fraction: float = 0.15,
    min_median_dbfs: float = -45.0,
) -> tuple[list[TranscriptSegment], int]:
    """Transcribe one speaker track, one pause-aligned clip per call.

    Times are absolute file time because the track keeps the meeting timeline.
    ``on_error="warn"`` keeps going after a failed clip; the default raises so
    a dead server is not reported as a silent transcript.

    Clips shorter than ``min_clip_s`` or below the energy gate are not sent to
    the model; they are counted in ``transcriber.stats`` so the stage can
    report them. Answers that look hallucinated are kept verbatim and marked
    ``low_confidence`` with a reason; native script is romanised.
    """
    samples, rate = audio.read_wav(track_path)
    hard = min(hard_max_s, max_clip_s - 0.5) if max_clip_s > 0 else hard_max_s
    effective_min = max(min_range_s, min_clip_s)
    stats = getattr(transcriber, "stats", None)
    if stats is not None:
        for key in ("clips_gated", "clips_flagged"):
            stats.setdefault(key, 0.0)

    def bump(key: str, amount: float = 1.0) -> None:
        if stats is not None:
            stats[key] = stats.get(key, 0.0) + amount

    # Ranges shorter than the gate are dropped by plan_pause_aware_clips;
    # count them here first so they are reported, not silently lost.
    for raw_start, raw_end in ranges:
        if float(raw_end) - float(raw_start) < effective_min - 1e-6:
            bump("clips_gated")
            bump("gated_too_short")
    windows = plan_pause_aware_clips(
        samples,
        rate,
        ranges,
        target_min_s=target_min_s,
        target_max_s=target_max_s,
        soft_max_s=min(soft_max_s, hard - 0.1),
        hard_max_s=hard,
        min_clip_s=effective_min,
        edge_pad_s=edge_pad_s,
        speech_intervals=speech_intervals,
    )
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    glossary = tuple(getattr(transcriber, "glossary", ()) or ())
    segments: list[TranscriptSegment] = []
    sent = 0
    for index, (start, end) in enumerate(windows):
        duration = float(end) - float(start)
        if duration < min_clip_s - 1e-6:
            bump("clips_gated")
            bump("gated_too_short")
            log.info("asr.audio_llm_clip_gated", start=start, end=end, reason="too_short")
            continue
        centres, levels = _frame_energies(samples, rate, start, end)
        if not levels:
            bump("clips_gated")
            bump("gated_no_audio")
            continue
        voiced = sum(1 for level in levels if level >= min_median_dbfs) / len(levels)
        levels_sorted = sorted(levels)
        median = levels_sorted[len(levels_sorted) // 2]
        if voiced < min_voiced_fraction or median < min_median_dbfs:
            bump("clips_gated")
            bump("gated_energy")
            log.info(
                "asr.audio_llm_clip_gated",
                start=start,
                end=end,
                reason="energy",
                voiced_fraction=round(voiced, 3),
                median_dbfs=round(median, 1),
            )
            continue
        clip = audio.slice_samples(samples, rate, start, end)
        if clip.size < int(min(0.05, min_range_s) * rate):
            bump("clips_gated")
            bump("gated_no_audio")
            continue
        clip_path = work / f"_llm_{segment_prefix}{index:04d}.wav"
        audio.write_wav(clip_path, clip, rate)
        try:
            text = transcriber.transcribe(clip_path)
        except AudioLLMError as exc:
            if on_error == "raise":
                raise
            log.warning("asr.audio_llm_clip_failed", start=start, end=end, error=str(exc))
            continue
        finally:
            clip_path.unlink(missing_ok=True)
        sent += 1
        if stats is not None:
            stats["audio_s"] = stats.get("audio_s", 0.0) + duration
        cleaned, reason = sanitise_output(text, duration, glossary)
        if not cleaned:
            continue
        if reason:
            bump("clips_flagged")
            for token in reason.split(","):
                bump(f"flag_{token}")
            log.warning(
                "asr.audio_llm_clip_flagged",
                start=start,
                end=end,
                reason=reason,
            )
        segments.append(
            TranscriptSegment(
                segment_id=f"{segment_prefix}{index:04d}",
                start=round(float(start), 3),
                end=round(float(end), 3),
                text=cleaned,
                low_confidence=reason is not None,
                confidence_reason=reason,
            )
        )
    return segments, sent
