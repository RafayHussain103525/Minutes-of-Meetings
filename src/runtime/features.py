"""Vectorised audio features for the CPU ONNX models.

Everything here is NumPy/SciPy over whole arrays: the 4 s windows of the
MossFormer2 loop must not walk samples in Python. Frame counts of the fbank and
of the STFT come from the same framing rule (no centring, trailing partial
frame dropped), so ``fbanks[t]`` and ``spectrum[t]`` describe the same 40 ms of
audio at 48 kHz.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window

_EPS = 1e-10


# --------------------------------------------------------------------------
# framing / spectra
# --------------------------------------------------------------------------
def frame_count(length: int, frame_len: int, frame_shift: int) -> int:
    if length < frame_len or frame_len <= 0 or frame_shift <= 0:
        return 0
    return 1 + (length - frame_len) // frame_shift


def frames(
    samples: np.ndarray,
    frame_len: int,
    frame_shift: int,
    *,
    window: str = "hamming",
    periodic: bool = False,
    remove_dc: bool = True,
    preemphasis: float = 0.0,
) -> np.ndarray:
    """[T, frame_len] contiguous float frames, zero padded to at least one."""
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    count = frame_count(signal.size, frame_len, frame_shift)
    if count == 0:
        padded = np.zeros(frame_len, dtype=np.float32)
        padded[: signal.size] = signal[:frame_len]
        signal = padded
        count = 1
    view = np.lib.stride_tricks.sliding_window_view(signal, frame_len)[::frame_shift]
    block = np.array(view[:count], dtype=np.float32, copy=True)
    if remove_dc:
        block -= block.mean(axis=1, keepdims=True)
    if preemphasis > 0:
        block[:, 1:] -= preemphasis * block[:, :-1].copy()
    window_fn = get_window(window, frame_len, fftbins=periodic).astype(np.float32)
    return block * window_fn


def spectrum(
    samples: np.ndarray,
    win_len: int,
    win_inc: int,
    fft_len: int,
    *,
    window: str = "hamming",
    periodic: bool = False,
) -> np.ndarray:
    """Complex STFT frames [T, fft_len // 2 + 1] (no centring).

    MossFormer2 was trained with ``torch.stft(center=False,
    window=torch.hamming_window(periodic=False))``, so the default here is the
    symmetric hamming window, not a periodic hann.
    """
    block = frames(
        samples,
        win_len,
        win_inc,
        window=window,
        periodic=periodic,
        remove_dc=False,
        preemphasis=0.0,
    )
    return np.fft.rfft(block, n=fft_len, axis=1)


def stft_centered(
    samples: np.ndarray,
    n_fft: int,
    hop: int,
    *,
    window: str = "hann",
    periodic: bool = True,
) -> np.ndarray:
    """``torch.stft(center=True, pad_mode='reflect')`` as [F, T] complex.

    TIGER's graph starts after this step: ONNX has no exporter for
    ``aten::stft``. The reflect padding and the periodic window are what torch
    uses, so the graph sees exactly the spectrum it was trained and exported on.
    """
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    pad = n_fft // 2
    mode = "reflect" if signal.size > pad else "constant"
    padded = np.pad(signal, (pad, pad), mode=mode)
    count = 1 + (padded.size - n_fft) // hop
    view = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:count]
    window_fn = get_window(window, n_fft, fftbins=periodic).astype(np.float32)
    return np.fft.rfft(view * window_fn, axis=1).T  # [F, T]


def istft_centered(
    spec: np.ndarray,
    n_fft: int,
    hop: int,
    length: int,
    *,
    window: str = "hann",
    periodic: bool = True,
) -> np.ndarray:
    """Inverse of :func:`stft_centered`, trimmed to ``length`` samples."""
    frames = np.fft.irfft(np.asarray(spec).T, n=n_fft, axis=1).astype(np.float32)
    window_fn = get_window(window, n_fft, fftbins=periodic).astype(np.float32)
    total = hop * max(0, frames.shape[0] - 1) + n_fft
    out = np.zeros(total, dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    for index in range(frames.shape[0]):
        start = index * hop
        out[start : start + n_fft] += frames[index] * window_fn
        norm[start : start + n_fft] += window_fn * window_fn
    out = np.divide(out, np.maximum(norm, _EPS))
    pad = n_fft // 2
    return out[pad : pad + length]


def inverse_spectrum(
    spec: np.ndarray,
    win_len: int,
    win_inc: int,
    fft_len: int,
    *,
    window: str = "hamming",
    periodic: bool = False,
) -> np.ndarray:
    """Overlap-add iSTFT of [T, bins] frames into a 1-D signal."""
    block = np.fft.irfft(spec, n=fft_len, axis=1)[:, :win_len].astype(np.float32)
    window_fn = get_window(window, win_len, fftbins=periodic).astype(np.float32)
    total = win_inc * max(0, spec.shape[0] - 1) + win_len
    out = np.zeros(total, dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    for index in range(spec.shape[0]):
        start = index * win_inc
        out[start : start + win_len] += block[index] * window_fn
        norm[start : start + win_len] += window_fn * window_fn
    np.divide(out, np.maximum(norm, _EPS), out=out)
    return out


# --------------------------------------------------------------------------
# Kaldi-style mel features
# --------------------------------------------------------------------------
def _hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log1p(np.asarray(freq, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.exp(mel / 1127.0) - 1.0)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    *,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Kaldi triangular filters, [n_mels, n_fft // 2 + 1] float32."""
    high = float(fmax if fmax is not None else sample_rate / 2.0)
    bins = n_fft // 2 + 1
    mel_points = np.linspace(
        _hz_to_mel(fmin), _hz_to_mel(high), n_mels + 2, dtype=np.float64
    )
    hz_points = _mel_to_hz(mel_points)
    freqs = np.linspace(0.0, sample_rate / 2.0, bins, dtype=np.float64)
    bank = np.zeros((n_mels, bins), dtype=np.float32)
    for index in range(n_mels):
        left, centre, right = hz_points[index : index + 3]
        rising = (freqs - left) / max(centre - left, _EPS)
        falling = (right - freqs) / max(right - centre, _EPS)
        bank[index] = np.clip(np.minimum(rising, falling), 0.0, None)
    return bank


def fbank(
    samples: np.ndarray,
    sample_rate: int,
    *,
    n_mels: int = 60,
    frame_len: int = 1920,
    frame_shift: int = 384,
    n_fft: int | None = None,
    window: str = "hamming",
    preemphasis: float = 0.97,
    dither: float = 0.0,
) -> np.ndarray:
    """Log mel filterbank energies [T, n_mels] (Kaldi defaults otherwise).

    ``dither=0`` on purpose: the upstream decoder uses 1.0, which adds random
    noise to every frame. Inference must be repeatable, and the ONNX export is
    verified against this same setting.
    """
    n_fft = n_fft or frame_len
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    if dither > 0:
        signal = signal + np.random.default_rng(0).normal(0.0, dither, signal.size).astype(
            np.float32
        )
    block = frames(
        signal,
        frame_len,
        frame_shift,
        window=window,
        periodic=False,
        remove_dc=True,
        preemphasis=preemphasis,
    )
    power = np.abs(np.fft.rfft(block, n=n_fft, axis=1)) ** 2
    bank = mel_filterbank(sample_rate, n_fft, n_mels)
    return np.log(np.maximum(power @ bank.T, _EPS)).astype(np.float32)


def delta(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Kaldi delta over time; edges replicate the first/last frame."""
    values = np.asarray(features, dtype=np.float32)
    if values.shape[0] < 2 or width <= 0:
        return np.zeros_like(values)
    padded = np.pad(values, ((width, width), (0, 0)), mode="edge")
    denominator = 2.0 * sum(index * index for index in range(1, width + 1))
    total = np.zeros_like(values)
    for step in range(1, width + 1):
        ahead = padded[width + step : width + step + values.shape[0]]
        behind = padded[width - step : width - step + values.shape[0]]
        total += step * (ahead - behind)
    return (total / denominator).astype(np.float32)


def stack_deltas(features: np.ndarray) -> np.ndarray:
    """[T, D] -> [T, 3D] (static + delta + delta-delta)."""
    static = np.asarray(features, dtype=np.float32)
    first = delta(static)
    second = delta(first)
    return np.concatenate([static, first, second], axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# window stitching
# --------------------------------------------------------------------------
def crossfade_add(
    target: np.ndarray,
    chunk: np.ndarray,
    start: int,
    *,
    fade: int,
) -> None:
    """Add ``chunk`` into ``target`` at ``start`` with linear edge crossfades.

    The 4 s denoise windows overlap by 0.25 s. A hard splice there clicks; a
    linear ramp on the overlap makes the two independent masks sum to one.
    """
    length = min(chunk.size, target.size - start)
    if length <= 0:
        return
    piece = chunk[:length].astype(np.float32, copy=True)
    if fade > 0 and length > 2 * fade:
        piece[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        piece[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    target[start : start + length] += piece
