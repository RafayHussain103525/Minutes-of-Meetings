"""Stage 2 - speech enhancement with MossFormer2_SE_48K on ONNX Runtime.

The meeting path is one model, one pass:

1. read the 48 kHz mono asset from Stage 1;
2. chop it into 4.0 s windows with 0.25 s overlap (192,000 samples at 48 kHz);
3. per window: Kaldi 60-bin fbank + delta + delta-delta -> ``fbanks``
   ``[1, T, 180]``, ONNX mask inference -> ``mask`` ``[1, T, 961]``, apply the
   mask to the window's own STFT (``win_len=1920, win_inc=384, fft_len=1920``)
   and overlap-add the iSTFT result;
4. resample the enhanced 48 kHz signal to 16 kHz mono PCM16 and write
   ``work/denoised.wav``.

Everything is vectorised NumPy/SciPy: the fbank and STFT of each 4 s window are
computed on whole arrays, never sample by sample.

Demucs is still here but only for the movie/music-bed case, behind
``AI_DENOISE__ENABLE_DEMUCS`` (default false). DeepFilterNet3 is no longer used:
MossFormer2_SE_48K replaces it, so the model inventory has one denoiser instead
of two.

The ONNX session is registered with the stage lease, so it is dropped before
Stage 3 starts (``src.pipeline.vram``).
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from src.runtime.features import crossfade_add, fbank, inverse_spectrum, spectrum, stack_deltas
from src.runtime.ort_session import (
    ORTModelMissingError,
    create_cpu_session,
    session_metrics,
)
from src.schemas.common import StageName
from src.schemas.media import DenoiseResult, IngestResult
from src.stages.base import BaseStage, StageError, StageDependencyError, optional_import
from src.utils import audio

_DEMUCS_HINT = (
    "pip install 'demucs @ https://github.com/adefossez/demucs/archive/refs/heads/main.tar.gz'"
)
#: Exported artifacts, relative to ``<models_root>/onnx``. INT8 is preferred
#: when it exists; dynamic quantization drifts on this mask network, so the
#: export keeps the FP32 graph as the fallback.
MOSSFORMER_ONNX = "mossformer2_se_48k.int8.onnx"
MOSSFORMER_ONNX_FP32 = "mossformer2_se_48k.onnx"


def window_starts(length: int, window: int, hop: int) -> list[int]:
    """Window offsets covering ``length`` samples, last window clamped."""
    if length <= window:
        return [0]
    starts = list(range(0, max(1, length - window + 1), hop))
    if starts[-1] + window < length:
        starts.append(max(0, length - window))
    return starts


def enhance_window(
    session: object,
    samples: np.ndarray,
    *,
    sample_rate: int,
    win_len: int,
    win_inc: int,
    fft_len: int,
    num_mels: int,
) -> np.ndarray:
    """Mask one window: fbank+delta -> ONNX mask -> masked iSTFT.

    The upstream decoder scales the waveform to int16 range (``* 32768``)
    before the fbank and the STFT, and divides the result back at the end. The
    log-mel features shift by ``log(32768)`` otherwise, and the mask was trained
    on the scaled features.
    """
    scale = 32768.0
    scaled = (np.asarray(samples, dtype=np.float32) * scale).astype(np.float32)
    features = stack_deltas(
        fbank(
            scaled,
            sample_rate,
            n_mels=num_mels,
            frame_len=win_len,
            frame_shift=win_inc,
            n_fft=fft_len,
            window="hamming",
        )
    )
    spec = spectrum(scaled, win_len, win_inc, fft_len, window="hamming")
    frames = min(features.shape[0], spec.shape[0])
    if frames == 0:
        return samples.astype(np.float32)
    inputs = session.get_inputs()  # type: ignore[attr-defined]
    name = inputs[0].name
    raw = session.run(None, {name: features[:frames][None, :, :]})[0]  # type: ignore[attr-defined]
    mask = np.asarray(raw, dtype=np.float32).reshape(frames, -1)
    bins = spec.shape[1]
    if mask.shape[1] != bins:
        raise StageError(
            f"MossFormer2 mask has {mask.shape[1]} bins, STFT has {bins}; "
            f"check fft_len={fft_len} against the exported model"
        )
    restored = inverse_spectrum(
        spec[:frames] * mask, win_len, win_inc, fft_len, window="hamming"
    )
    return (restored / scale).astype(np.float32)


class DenoiseStage(BaseStage):
    name = StageName.DENOISE
    artifact_name = "denoise.json"
    heavy_models = ("mossformer2_se_48k", "demucs")
    requires_gpu = False

    def execute(self) -> DenoiseResult:
        settings = self.ctx.settings
        cfg = settings.denoise
        ingest = self.ctx.load_artifact("ingest.json", IngestResult)
        source = Path(ingest.asset.path)

        if not cfg.enabled:
            self.warn("denoise disabled by configuration; audio only resampled to 16 kHz")
            return self._finalise(source, backend="disabled")

        vocals_path = source
        energy_ratio: float | None = None
        demucs_model: str | None = None
        demucs_effective: bool | None = None
        if cfg.enable_demucs or cfg.backend == "demucs":
            try:
                vocals_path, energy_ratio = self._strip_media(source)
                demucs_model = cfg.demucs_model
                demucs_effective = energy_ratio <= cfg.demucs_ineffective_ratio
            except StageDependencyError:
                raise
            except Exception as exc:  # noqa: BLE001 - never lose the meeting audio
                self.warn(f"demucs pass failed ({exc}); continuing with normalised audio")
                vocals_path = source
            self.unload_model("demucs")

        enhanced = self._mossformer(vocals_path)
        self.unload_model("mossformer2_se_48k")
        result = self._finalise(enhanced, backend="mossformer2_se_48k")
        return result.model_copy(
            update={
                "input_path": str(source),
                "vocals_path": str(vocals_path) if vocals_path != source else None,
                "demucs_model": demucs_model,
                "vocals_energy_ratio": energy_ratio,
                "demucs_effective": demucs_effective,
                "warnings": list(self.warnings),
            }
        )

    # -- MossFormer2_SE_48K --------------------------------------------------
    def _mossformer(self, source: Path) -> Path:
        cfg = self.ctx.settings.denoise
        settings = self.ctx.settings
        onnx_path = settings.resolve_onnx(cfg.mossformer_onnx_path, MOSSFORMER_ONNX)
        if cfg.mossformer_onnx_path is None and not onnx_path.is_file():
            onnx_path = settings.resolve_onnx(None, MOSSFORMER_ONNX_FP32)
        try:
            session = self.load_model(
                "mossformer2_se_48k",
                lambda: create_cpu_session(onnx_path, settings.cpu_threads),
                hint="onnxruntime + scripts/export_models_onnx.py --model mossformer2",
            )
        except ORTModelMissingError as exc:
            raise StageDependencyError(str(exc)) from exc

        sample_rate = cfg.mossformer_sample_rate
        stream_source = source
        temporary: Path | None = None
        with wave.open(str(source), "rb") as probe:
            source_rate = probe.getframerate()
            source_width = probe.getsampwidth()
        if source_width != 2:
            raise StageError(
                f"denoise input must be 16-bit PCM, got {source_width * 8}-bit"
            )
        if source_rate != sample_rate:
            temporary = self.ctx.path("work", "_mossformer_48k.wav")
            try:
                audio.resample_wav(
                    source,
                    temporary,
                    sample_rate,
                    ffmpeg_binary=settings.audio.ffmpeg_binary,
                )
            except audio.AudioError:
                samples, rate = audio.read_wav(source)
                audio.write_wav(
                    temporary,
                    audio.resample_audio(samples, rate, sample_rate),
                    sample_rate,
                )
            stream_source = temporary

        try:
            destination, windows, total_frames, sum_squares = self._stream_mossformer(
                stream_source, destination=self.ctx.path("work", "enhanced_48k.wav"),
                session=session, sample_rate=sample_rate, cfg=cfg,
            )
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        rms = math.sqrt(sum_squares / total_frames) if total_frames else 0.0
        rms_dbfs = max(-120.0, 20.0 * math.log10(rms)) if rms > 1e-9 else -120.0
        self.metrics.update(
            mossformer_windows=float(windows),
            **session_metrics(session),
            output_rms_dbfs=round(rms_dbfs, 2),
        )
        self.log.info(
            "denoise.mossformer_done",
            windows=windows,
            seconds=round(total_frames / sample_rate, 2),
            onnx=onnx_path.name,
        )
        return destination

    def _stream_mossformer(
        self,
        source: Path,
        *,
        destination: Path,
        session: object,
        sample_rate: int,
        cfg: object,
    ) -> tuple[Path, int, int, float]:
        """Run MossFormer2 one 4 s window at a time, streaming the WAV.

        The full 48 kHz waveform of a 6-hour meeting is ~4 GB in float32. This
        loop keeps only one window plus the overlap tail of the previous one in
        memory, and writes each finalized block straight to the output WAV, so
        memory stays constant and the CPU cache is not thrashed by a full-file
        buffer.
        """
        window = int(round(cfg.mossformer_window_s * sample_rate))
        hop = max(1, window - int(round(cfg.mossformer_overlap_s * sample_rate)))
        fade = max(0, window - hop)
        destination.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(source), "rb") as reader, wave.open(
            str(destination), "wb"
        ) as writer:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            total = reader.getnframes()
            if width != 2:
                raise StageError(
                    f"denoise input must be 16-bit PCM, got {width * 8}-bit"
                )
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(rate)
            starts = window_starts(total, window, hop)
            pending = np.zeros(window, dtype=np.float32)
            pending_start = 0
            sum_squares = 0.0

            def flush(count: int) -> None:
                nonlocal sum_squares
                if count <= 0:
                    return
                block = pending[:count]
                sum_squares += float(np.sum(np.square(block, dtype=np.float64)))
                pcm = (np.clip(block, -1.0, 1.0) * 32767.0).astype("<i2")
                writer.writeframes(pcm.tobytes())

            for start in starts:
                shift = start - pending_start
                if shift > 0:
                    flush(min(shift, max(0, total - pending_start)))
                    if shift < window:
                        pending[: window - shift] = pending[shift:]
                        pending[window - shift :] = 0.0
                    else:
                        pending[:] = 0.0
                    pending_start = start

                reader.setpos(start)
                raw = reader.readframes(min(window, max(0, total - start)))
                chunk = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if channels > 1:
                    chunk = chunk.reshape(-1, channels).mean(axis=1)
                valid = min(window, max(0, total - start))
                if chunk.size < window:
                    chunk = np.pad(chunk, (0, window - chunk.size))
                residual = chunk.astype(np.float32, copy=True)
                try:
                    cleaned = enhance_window(
                        session,
                        chunk,
                        sample_rate=sample_rate,
                        win_len=cfg.mossformer_win_len,
                        win_inc=cfg.mossformer_win_inc,
                        fft_len=cfg.mossformer_fft_len,
                        num_mels=cfg.mossformer_num_mels,
                    )
                except StageError:
                    raise
                except Exception as exc:  # noqa: BLE001 - a bad window must not kill the file
                    self.warn(
                        f"MossFormer2 failed on window at {start / sample_rate:.1f}s: {exc}"
                    )
                    cleaned = residual
                crossfade_add(pending, cleaned[:valid], 0, fade=fade)

            flush(min(window, max(0, total - pending_start)))
        return destination, len(starts), total, sum_squares

    # -- output -------------------------------------------------------------
    def _finalise(self, source: Path, *, backend: str) -> DenoiseResult:
        """Resample 48 kHz to the canonical 16 kHz and probe the result."""
        settings = self.ctx.settings
        target = settings.audio.target_sample_rate
        destination = self.ctx.path("work", "denoised.wav")
        samples, sample_rate = audio.read_wav(source)
        if sample_rate == target:
            audio.write_wav(destination, samples, target)
        else:
            try:
                audio.resample_wav(
                    source, destination, target, ffmpeg_binary=settings.audio.ffmpeg_binary
                )
            except audio.AudioError as exc:
                self.warn(f"ffmpeg resampler failed ({exc}); using scipy polyphase")
                audio.write_wav(
                    destination, audio.resample_audio(samples, sample_rate, target), target
                )

        asset = audio.probe_asset(destination, settings.audio)
        if not asset.is_canonical:
            raise StageError(
                f"denoise output is not canonical: {asset.sample_rate}Hz "
                f"{asset.channels}ch {asset.codec}"
            )
        self.metrics.update(
            duration_s=round(asset.duration_s, 3),
            output_sample_rate=float(asset.sample_rate),
            denoise_backend_mossformer=1.0 if backend == "mossformer2_se_48k" else 0.0,
        )
        return DenoiseResult(
            asset=asset,
            input_path=str(source),
            denoised_path=str(destination),
            enhanced_path=str(source),
            denoise_backend=backend,
            onnx_model=MOSSFORMER_ONNX if backend == "mossformer2_se_48k" else None,
            mossformer_applied=backend == "mossformer2_se_48k",
            warnings=list(self.warnings),
        )

    # -- optional music-bed pass -------------------------------------------
    def _strip_media(self, source: Path) -> tuple[Path, float]:
        """Demucs vocals stem, opt-in only: it removes music, not room noise."""
        demucs_api = optional_import("demucs.api", _DEMUCS_HINT)
        cfg = self.ctx.settings.denoise
        separator = self.load_model(
            "demucs",
            lambda: demucs_api.Separator(
                model=cfg.demucs_model,
                device=cfg.demucs_device or self.ctx.settings.device,
                shifts=cfg.demucs_shifts,
                overlap=cfg.demucs_overlap,
                segment=cfg.demucs_segment_s,
                progress=False,
            ),
            hint=_DEMUCS_HINT,
        )
        self.log.info("demucs.separating", model=cfg.demucs_model, source=source.name)
        _origin, stems = separator.separate_audio_file(str(source))
        vocals = stems.get(cfg.vocal_stem)
        if vocals is None:
            raise StageError(f"demucs returned stems {sorted(stems)} without {cfg.vocal_stem!r}")

        array = vocals.detach().cpu().numpy() if hasattr(vocals, "detach") else np.asarray(vocals)
        if array.ndim == 2:
            array = array.mean(axis=0) if array.shape[0] <= 8 else array.mean(axis=1)
        source_rate = int(getattr(separator, "samplerate", 44_100))
        mono = audio.resample_audio(
            np.asarray(array, dtype=np.float32), source_rate, cfg.mossformer_sample_rate
        )

        mix, mix_rate = audio.read_wav(source)
        mix = audio.resample_audio(mix, mix_rate, cfg.mossformer_sample_rate)
        ratio = audio.energy_ratio(mono, mix)
        if ratio < cfg.demucs_min_vocals_energy_ratio:
            self.warn(
                f"vocals stem holds only {ratio:.1%} of mix energy; "
                "assuming music-free speech and keeping the original"
            )
            self.metrics["demucs_rejected"] = 1.0
            return source, ratio
        if ratio > cfg.demucs_ineffective_ratio:
            self.warn(
                f"demucs kept {ratio:.0%} of the mix energy (above "
                f"{cfg.demucs_ineffective_ratio:.0%}): background not removed"
            )
            self.metrics["demucs_ineffective"] = 1.0
        destination = self.ctx.path("work", "vocals.wav")
        audio.write_wav(destination, mono, cfg.mossformer_sample_rate)
        self.metrics["demucs_energy_ratio"] = round(ratio, 4)
        return destination, ratio

    # -- degraded mode ------------------------------------------------------
    def degraded_fallback(self, exc: StageDependencyError) -> DenoiseResult:
        ingest = self.ctx.load_artifact("ingest.json", IngestResult)
        self.warn(f"denoise skipped: {exc}")
        return self._finalise(Path(ingest.asset.path), backend="disabled")
