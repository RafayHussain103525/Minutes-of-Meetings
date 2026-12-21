"""FFmpeg standardisation plus dependency-free PCM16 WAV helpers.

Every internal asset is 16 kHz mono 16-bit PCM, so WAV I/O uses the stdlib
``wave`` module and only resampling needs scipy. Nothing here loads a model.
"""

from __future__ import annotations

import json
import math
import subprocess
import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.signal import resample_poly

from config.settings import AudioSettings
from src.schemas.media import AudioAsset, LoudnessMeasurement
from src.utils.logging import get_logger

log = get_logger(__name__)

_INT16_SCALE = 32768.0
_SILENCE_DB = -120.0


class AudioError(RuntimeError):
    """Base class for audio handling problems."""


class AudioValidationError(AudioError):
    """The input cannot be used (missing stream, too long, wrong format)."""


class FFmpegError(AudioError):
    """An FFmpeg/FFprobe invocation failed."""


@dataclass(frozen=True)
class ProbeInfo:
    duration_s: float
    sample_rate: int
    channels: int
    codec: str | None
    bit_depth: int | None
    has_audio: bool
    container: str | None
    size_bytes: int


def run_command(
    command: Sequence[str], *, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run an external command; raise :class:`FFmpegError` with stderr context.

    ``timeout=None`` (the default) lets a multi-hour recording finish its
    FFmpeg pass instead of failing on a fixed wall-clock cap.
    """
    log.debug("exec", command=" ".join(command[:12]))
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FFmpegError(f"binary not found: {command[0]!r}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"command timed out after {timeout}s: {command[0]!r}") from exc
    if completed.returncode != 0:
        raise FFmpegError(
            f"{command[0]!r} exited {completed.returncode}: {tail(completed.stderr, 1200)}"
        )
    return completed


def tail(text: str | None, limit: int = 800) -> str:
    if not text:
        return "<no output>"
    stripped = text.strip()
    return stripped[-limit:]


def probe_media(path: str | Path, settings: AudioSettings) -> ProbeInfo:
    if not Path(path).is_file():
        raise AudioValidationError(f"input does not exist: {path}")
    completed = run_command(
        [
            settings.ffprobe_binary,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    try:
        payload: dict[str, Any] = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"could not parse ffprobe output for {path}") from exc

    streams = payload.get("streams") or []
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    container = payload.get("format") or {}
    duration = _as_float(container.get("duration"))
    if duration is None and audio is not None:
        duration = _as_float(audio.get("duration"))
    sample_rate = int(_as_float((audio or {}).get("sample_rate")) or 0)
    channels = int((audio or {}).get("channels") or 0)
    return ProbeInfo(
        duration_s=duration or 0.0,
        sample_rate=sample_rate,
        channels=channels,
        codec=(audio or {}).get("codec_name"),
        bit_depth=_as_float((audio or {}).get("bits_per_raw_sample")),
        has_audio=audio is not None,
        container=container.get("format_name"),
        size_bytes=int(_as_float(container.get("size")) or 0),
    )


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Pull the last JSON object out of FFmpeg's stderr (loudnorm block)."""
    if not text:
        return None
    candidates = []
    start = text.rfind("{")
    while start != -1:
        candidates.append(text[start : text.rfind("}") + 1])
        start = text.rfind("{", 0, start)
    for candidate in candidates:
        # FFmpeg legitimately prints -inf for silent inputs, which is not JSON.
        normalised = candidate.replace("-inf", "-70.0").replace("inf", "70.0").replace("nan", "0.0")
        try:
            parsed = json.loads(normalised)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "input_i" in parsed:
            return parsed
    return None


def measure_loudness(path: str | Path, settings: AudioSettings) -> LoudnessMeasurement | None:
    """EBU R128 analysis pass (pass 1 of the two-pass loudnorm)."""
    filter_spec = (
        f"loudnorm=I={settings.loudness_target_lufs}"
        f":TP={settings.loudness_true_peak_db}"
        f":LRA={settings.loudness_range_lu}"
        ":print_format=json"
    )
    completed = run_command(
        [
            settings.ffmpeg_binary,
            "-hide_banner",
            "-nostdin",
            "-i",
            str(path),
            "-vn",
            "-af",
            filter_spec,
            "-f",
            "null",
            "-",
        ]
    )
    payload = _extract_json_object(completed.stderr or "")
    if payload is None:
        log.warning("loudnorm.measurement_unparsed", path=str(path))
        return None
    return LoudnessMeasurement(
        input_i=_as_float(payload.get("input_i")),
        input_tp=_as_float(payload.get("input_tp")),
        input_lra=_as_float(payload.get("input_lra")),
        input_thresh=_as_float(payload.get("input_thresh")),
        target_offset=_as_float(payload.get("target_offset")),
    )


def build_loudnorm_filter(
    settings: AudioSettings,
    measured: LoudnessMeasurement | None,
    *,
    leveling: bool = False,
    target_rate: int | None = None,
) -> str:
    base = (
        f"loudnorm=I={settings.loudness_target_lufs}"
        f":TP={settings.loudness_true_peak_db}"
        f":LRA={settings.loudness_range_lu}"
    )
    if measured and all(
        value is not None
        for value in (measured.input_i, measured.input_tp, measured.input_lra, measured.input_thresh)
    ):
        linear = (
            f"{base}:measured_I={measured.input_i}"
            f":measured_TP={measured.input_tp}"
            f":measured_LRA={measured.input_lra}"
            f":measured_thresh={measured.input_thresh}"
            f":offset={measured.target_offset or 0.0}"
            ":linear=true:print_format=summary"
        )
    else:
        log.warning("loudnorm.single_pass", reason="measurement unavailable")
        linear = f"{base}:print_format=summary"
    chain = f"{settings.leveling_filter},{linear}" if leveling else linear
    return f"{chain},aresample={target_rate or settings.target_sample_rate}"


def standardise_audio(
    source: str | Path,
    destination: str | Path,
    settings: AudioSettings,
    measured: LoudnessMeasurement | None = None,
    *,
    leveling: bool = False,
    target_rate: int | None = None,
) -> Path:
    """Decode any input to mono PCM16 WAV with dynaudnorm + EBU R128."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rate = int(target_rate or settings.target_sample_rate)
    filter_spec = build_loudnorm_filter(
        settings, measured, leveling=leveling, target_rate=rate
    )
    run_command(
        [
            settings.ffmpeg_binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-sn",
            "-dn",
            "-af",
            filter_spec,
            "-ac",
            str(settings.target_channels),
            "-ar",
            str(rate),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(destination),
        ]
    )
    if not destination.is_file() or destination.stat().st_size <= 44:
        raise FFmpegError(f"standardisation produced no audio: {destination}")
    return destination


def probe_asset(path: str | Path, settings: AudioSettings) -> AudioAsset:
    info = probe_media(path, settings)
    if not info.has_audio:
        raise AudioValidationError(f"no audio stream in {path}")
    if info.duration_s <= 0:
        raise AudioValidationError(f"zero-length audio in {path}")
    return AudioAsset(
        path=str(Path(path)),
        sample_rate=info.sample_rate,
        channels=info.channels,
        duration_s=info.duration_s,
        codec=info.codec,
        bit_depth=int(info.bit_depth) if info.bit_depth else None,
        size_bytes=info.size_bytes or Path(path).stat().st_size,
    )


# --------------------------------------------------------------------------
# PCM helpers
# --------------------------------------------------------------------------
def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM16 WAV as float32 in [-1, 1]; mono is returned 1-D."""
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2:
            raise AudioValidationError(
                f"{path}: expected 16-bit PCM, got {handle.getsampwidth() * 8}-bit"
            )
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / _INT16_SCALE
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write float samples as mono PCM16, clipping instead of wrapping.

    Blocks are converted in chunks so a 6-hour speaker canvas does not need
    three extra full-length copies in RAM before it reaches the disk.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = np.asarray(samples, dtype=np.float32).reshape(-1)
    block_size = 1 << 20
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        for offset in range(0, flat.size, block_size):
            block = np.clip(flat[offset : offset + block_size], -1.0, 1.0)
            handle.writeframes((block * 32767.0).astype("<i2").tobytes())
    return path


def resample_wav(
    source: str | Path,
    destination: str | Path,
    target_rate: int,
    *,
    ffmpeg_binary: str = "ffmpeg",
) -> Path:
    """Resample a PCM WAV with FFmpeg's polyphase resampler (48k -> 16k)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            ffmpeg_binary,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(int(target_rate)),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(destination),
        ]
    )
    return destination


def resample_audio(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    return resample_poly(samples, up, down).astype(np.float32)


def slice_samples(
    samples: np.ndarray, sample_rate: int, start: float, end: float
) -> np.ndarray:
    first = max(0, int(round(start * sample_rate)))
    last = min(samples.shape[0], int(round(end * sample_rate)))
    if last <= first:
        return np.zeros(0, dtype=np.float32)
    return samples[first:last]


def samples_at(samples: np.ndarray, sample_rate: int, start: float) -> int:
    return max(0, int(round(start * sample_rate)))


def peak_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return _SILENCE_DB
    peak = float(np.max(np.abs(samples)))
    return _to_db(peak)


def rms_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return _SILENCE_DB
    return _to_db(float(np.sqrt(np.mean(np.square(samples)))))


def _to_db(amplitude: float) -> float:
    if amplitude <= 1e-9:
        return _SILENCE_DB
    return max(_SILENCE_DB, 20.0 * math.log10(amplitude))


def energy_ratio(numerator: np.ndarray, denominator: np.ndarray) -> float:
    """RMS ratio used to sanity-check Demucs' vocals stem."""
    if numerator.size == 0 or denominator.size == 0:
        return 0.0
    num = float(np.sqrt(np.mean(np.square(numerator))))
    den = float(np.sqrt(np.mean(np.square(denominator))))
    return 0.0 if den <= 1e-9 else min(1.0, num / den)


def apply_edge_fade(samples: np.ndarray, sample_rate: int, fade_ms: float = 8.0) -> np.ndarray:
    """Short linear fades so concatenated clips do not click."""
    fade = int(sample_rate * fade_ms / 1000.0)
    if fade <= 0 or samples.size <= 2 * fade:
        return samples
    ramped = samples.copy()
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    ramped[:fade] *= ramp
    ramped[-fade:] *= ramp[::-1]
    return ramped


def duration_of(samples: np.ndarray, sample_rate: int) -> float:
    return 0.0 if sample_rate <= 0 else samples.shape[0] / float(sample_rate)
