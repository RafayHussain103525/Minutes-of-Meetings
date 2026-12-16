"""Stage 6 alternative - transcription through a local audio LLM.

Ollama 0.40+ serves an OpenAI-style ``/v1/audio/transcriptions`` route for the
models that carry the ``audio`` capability (``lfm3-audio:2b`` is the small one
in the library). This module is the client for that route plus the clip loop
that turns one speaker track into segments.

Why it exists: the pipeline already cuts each speaker's speech into turn ranges
before Stage 6 decodes it, so an audio model can be dropped in without touching
any other stage. What this path cannot give back is word timestamps, a
log-probability, or a language probability - the audio model returns text only
(:class:`src.schemas.transcript.TranscriptSegment` keeps ``avg_logprob``,
``no_speech_prob`` and the word list ``None``/empty for that reason). Segment
times come from the diarized range that was sent, not from the model.

Two request shapes, one switch (``AI_ASR__AUDIO_LLM_MODE``):

* ``transcriptions`` - OpenAI-compatible multipart, native script back::

    POST {base_url}/v1/audio/transcriptions
      model=<name>        file=<clip.wav>        language=<code, optional>

  The answer is ``{"text": "..."}``. A prose answer or a JSON wrapper both
  parse: the text is taken from ``text`` when present, else from the body.

* ``chat`` - ``/v1/chat/completions`` with the clip as base64 ``input_audio``
  and a written prompt. Measured on the same Urdu clips, the transcription
  route answered in native Urdu script and the chat route, asked for Roman
  Urdu, answered in readable Roman letters. The chat route is the default for
  that reason: it also removes the romanisation step for this provider.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

from src.schemas.transcript import TranscriptSegment
from src.utils import audio
from src.utils.logging import get_logger

log = get_logger(__name__)


class AudioLLMError(RuntimeError):
    """The audio model could not transcribe the clip."""


def split_long_ranges(
    ranges: Sequence[tuple[float, float]], max_clip_s: float
) -> list[tuple[float, float]]:
    """Cut every range into windows of at most ``max_clip_s`` seconds.

    Audio models take one file per request and a very long file costs one long
    decode; small windows also keep the model from summarizing instead of
    transcribing. Times stay absolute file time.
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


DEFAULT_CHAT_PROMPT = (
    "Transcribe this speech in Roman Urdu (Urdu written in English letters). "
    "Keep the speaker's own words; do not translate them. "
    "Only output the transcription."
)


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
        timeout_s: float = 600.0,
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
        self.stats: dict[str, float] = {"clips": 0.0, "audio_s": 0.0, "wall_s": 0.0}
        self._client = http_client or httpx.Client(
            base_url=ipv4_base_url(self.base_url),
            timeout=httpx.Timeout(timeout_s, connect=10.0),
        )

    def transcribe(self, clip_path: str | Path) -> str:
        clip_path = Path(clip_path)
        started = time.perf_counter()
        try:
            if self.mode == "chat":
                response = self._post_chat(clip_path)
            else:
                response = self._post_transcriptions(clip_path)
        except httpx.TransportError as exc:
            raise AudioLLMError(
                f"audio model {self.model} unreachable at {self.base_url}: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise AudioLLMError(
                f"audio model {self.model} returned {response.status_code}: "
                f"{response.text[:300]!r}"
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

    def _post_chat(self, clip_path: Path) -> httpx.Response:
        encoded = base64.b64encode(clip_path.read_bytes()).decode()
        return self._client.post(
            "/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {
                                "type": "input_audio",
                                "input_audio": {"data": encoded, "format": "wav"},
                            },
                        ],
                    }
                ],
                "stream": False,
                # Gemma 4 thinks by default; a transcript is not a reasoning
                # task and the thinking tokens only cost CPU time.
                "reasoning_effort": "none",
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "language": self.language,
            "mode": self.mode,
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
) -> tuple[list[TranscriptSegment], int]:
    """Transcribe one speaker track, one clip per turn range.

    Times are absolute file time because the track keeps the meeting timeline.
    ``on_error="warn"`` keeps going after a failed clip; the default raises so
    a dead server is not reported as a silent transcript.
    """
    samples, rate = audio.read_wav(track_path)
    windows = split_long_ranges(ranges, max_clip_s)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    segments: list[TranscriptSegment] = []
    sent = 0
    for index, (start, end) in enumerate(windows):
        clip = audio.slice_samples(samples, rate, start, end)
        if clip.size < int(min_range_s * rate):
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
        transcriber.stats["audio_s"] += float(end) - float(start)
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                segment_id=f"{segment_prefix}{index:04d}",
                start=round(float(start), 3),
                end=round(float(end), 3),
                text=text,
            )
        )
    return segments, sent
