"""Stage 4 - selective target speaker extraction.

Only overlap windows go through a separation network. Everything else is
sliced straight out of the cleaned WAV, so clean speech is never degraded and
no global speaker permutation can be introduced.

The separator is TIGER-speech (<1M parameters, 16 kHz, 2 speakers) on ONNX
Runtime. It runs on 0.4-12 s overlap crops with 0.15 s of context and is never
loaded for clean speech. When every crop is done the TIGER session is dropped,
then WeSpeaker ResNet34-LM (ONNX) re-identifies the separated streams against
the Stage 3 voiceprints with a one-to-one (Hungarian) cosine assignment
restricted to the speakers active in that window. Two models, in sequence.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from config.settings import SeparationSettings
from src.schemas.common import StageName
from src.schemas.diarization import DiarizationResult, OverlapWindow, Voiceprint
from src.schemas.media import DenoiseResult
from src.runtime.features import fbank, istft_centered, stft_centered
from src.runtime.ort_session import ORTModelMissingError, create_cpu_session
from src.schemas.separation import ClipSource, SegmentClip, SeparationResult, SeparationStats
from src.stages.base import BaseStage, StageDependencyError, StageError, optional_import
from src.utils import audio, intervals
from src.utils.matching import assign, cosine_matrix, l2_normalize

_MOSS_HINT = "pip install 'audio-intelligence[mossformer2]'  # ClearerVoice-Studio MossFormer2"
_SEPFORMER_HINT = "pip install speechbrain  # legacy SepFormer fallback"
_TIGER_HINT = "onnxruntime + scripts/export_models_onnx.py --model tiger"
WESPEAKER_ONNX = "wespeaker_resnet34.int8.onnx"
#: FP32 graph: ORT's CPU provider has no ConvInteger kernel for the INT8 graph.
WESPEAKER_ONNX_FP32 = "wespeaker_resnet34.onnx"
TIGER_ONNX = "tiger_speech.onnx"
_WESPEAKER_RATE = 16_000

_VOICED_RMS_DBFS = -45.0
_FRAME_S = 0.02


# --------------------------------------------------------------------------
# Pure planning / matching helpers (unit tested without models)
# --------------------------------------------------------------------------
def plan_clean_segments(
    turns: Sequence,
    windows: Sequence[OverlapWindow],
    min_clip_s: float,
    merge_gap_s: float,
) -> list[tuple[str, float, float]]:
    """Single-speaker audio only: turns minus overlap windows, then merged.

    Subtracting the windows (rather than dropping turns flagged ``overlap``)
    keeps the single-speaker edges of a partially overlapped turn.
    """
    holes = [(window.start, window.end) for window in windows]
    by_speaker: dict[str, list[intervals.Interval]] = defaultdict(list)
    for turn in turns:
        for start, end in intervals.subtract([(turn.start, turn.end)], holes):
            by_speaker[turn.speaker_id].append((start, end))

    planned: list[tuple[str, float, float]] = []
    for speaker_id, spans in by_speaker.items():
        for start, end in intervals.merge(spans, gap=merge_gap_s):
            if end - start >= min_clip_s:
                planned.append((speaker_id, start, end))
    return sorted(planned, key=lambda item: item[1])


def separation_windows(
    windows: Sequence[OverlapWindow],
    duration: float,
    cfg: SeparationSettings,
) -> list[tuple[OverlapWindow, list[tuple[float, float]]]]:
    """Clamp and split overlap windows into separator-sized crops."""
    result: list[tuple[OverlapWindow, list[tuple[float, float]]]] = []
    for window in windows:
        start = max(0.0, window.start - cfg.context_pad_s)
        end = min(duration, window.end + cfg.context_pad_s)
        if end - start < cfg.min_window_s:
            continue
        crops: list[tuple[float, float]] = []
        cursor = start
        while cursor < end - 1e-6:
            crop_end = min(end, cursor + cfg.max_window_s)
            if crop_end - cursor >= cfg.min_window_s:
                crops.append((round(cursor, 3), round(crop_end, 3)))
            cursor = crop_end
        result.append((window, crops))
    return result


def match_streams(
    stream_vectors: Sequence[Sequence[float]],
    voiceprints: Sequence[Voiceprint],
    threshold: float,
) -> tuple[dict[int, tuple[str, float]], int]:
    """One-to-one match of separated streams to global speakers.

    Streams below ``threshold`` are still attributed to their best speaker (the
    audio is real and must not be dropped) but counted as unmatched so the job
    report shows the separation was ambiguous.
    """
    if not stream_vectors or not voiceprints:
        return {}, len(stream_vectors)
    scores = cosine_matrix(stream_vectors, [vp.embedding for vp in voiceprints])
    mapping: dict[int, tuple[str, float]] = {
        row: (voiceprints[col].speaker_id, round(score, 4))
        for row, col, score in assign(scores, threshold)
    }
    unmatched = 0
    for row in range(len(stream_vectors)):
        if row in mapping:
            continue
        best = max(range(len(voiceprints)), key=lambda col: scores[row][col])
        mapping[row] = (voiceprints[best].speaker_id, round(scores[row][best], 4))
        unmatched += 1
    return mapping, unmatched


def coerce_streams(payload: object) -> list[np.ndarray]:
    """Normalise whatever a separator returns into 1-D float arrays."""
    if isinstance(payload, dict):
        if not payload:
            return []
        payload = next(iter(payload.values()))
    if isinstance(payload, (list, tuple)):
        return [np.asarray(item, dtype=np.float32).reshape(-1) for item in payload]
    array = np.asarray(payload, dtype=np.float32)
    if array.ndim == 1:
        return [array]
    if array.ndim == 3:
        array = array[0]
    if array.ndim == 2:
        # ClearerVoice returns (streams, samples); guard the transposed case.
        if array.shape[0] > array.shape[1]:
            array = array.T
        return [array[index].astype(np.float32) for index in range(array.shape[0])]
    raise StageError(f"unexpected separator output shape {array.shape}")


def voiced_ratio(samples: np.ndarray, sample_rate: int) -> float:
    if samples.size == 0:
        return 0.0
    frame = max(1, int(sample_rate * _FRAME_S))
    usable = samples[: (samples.size // frame) * frame]
    if usable.size == 0:
        return 0.0
    frames = usable.reshape(-1, frame)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    threshold = 10.0 ** (_VOICED_RMS_DBFS / 20.0)
    return float(np.mean(rms >= threshold))


class SeparateStage(BaseStage):
    name = StageName.SEPARATE
    artifact_name = "separation.json"
    heavy_models = ("tiger", "mossformer2", "sepformer", "wespeaker", "ecapa")
    requires_gpu = False

    def execute(self) -> SeparationResult:
        settings = self.ctx.settings
        cfg = settings.separation
        diarization = self.ctx.load_artifact("diarization.json", DiarizationResult)
        denoise = self.ctx.load_artifact("denoise.json", DenoiseResult)
        cleaned = Path(denoise.asset.path)
        samples, sample_rate = audio.read_wav(cleaned)
        duration = audio.duration_of(samples, sample_rate) or diarization.duration_s

        clips: list[SegmentClip] = []
        stats = SeparationStats(overlap_windows=len(diarization.overlaps))

        clean_plan = plan_clean_segments(
            diarization.turns,
            diarization.overlaps,
            cfg.min_clip_s,
            cfg.merge_same_speaker_gap_s,
        )
        for speaker_id, start, end in clean_plan:
            clip = audio.slice_samples(samples, sample_rate, start, end)
            clips.append(
                self._write_clip(
                    clip,
                    sample_rate,
                    speaker_id,
                    start,
                    end,
                    ClipSource.CLEAN,
                    index=len(clips),
                )
            )

        if not cfg.enabled:
            self.warn("separation disabled; overlap windows are left unattributed")
            stats.windows_skipped = len(diarization.overlaps)
        else:
            self._separate_overlaps(
                samples, sample_rate, duration, diarization, cfg, clips, stats
            )

        stats.total_clips = len(clips)
        stats.clean_clips = sum(1 for clip in clips if clip.source is ClipSource.CLEAN)
        stats.separated_clips = sum(1 for clip in clips if clip.source is ClipSource.SEPARATED)
        stats.separated_audio_s = round(
            sum(clip.duration_s for clip in clips if clip.source is ClipSource.SEPARATED), 2
        )
        stats.separated_audio_ratio = round(
            min(1.0, stats.separated_audio_s / duration) if duration else 0.0, 4
        )
        self.metrics.update(
            clips=float(stats.total_clips),
            clean_clips=float(stats.clean_clips),
            separated_clips=float(stats.separated_clips),
            overlap_windows=float(stats.overlap_windows),
            windows_separated=float(stats.windows_separated),
            windows_skipped=float(stats.windows_skipped),
            unmatched_streams=float(stats.unmatched_streams),
            separated_audio_ratio=stats.separated_audio_ratio,
        )
        return SeparationResult(
            audio_path=str(cleaned),
            duration_s=round(duration, 3),
            backend=cfg.backend,
            clips=clips,
            stats=stats,
            warnings=list(self.warnings),
        )

    # -- overlap handling ---------------------------------------------------
    def _separate_overlaps(
        self,
        samples: np.ndarray,
        sample_rate: int,
        duration: float,
        diarization: DiarizationResult,
        cfg: SeparationSettings,
        clips: list[SegmentClip],
        stats: SeparationStats,
    ) -> None:
        planned = separation_windows(diarization.overlaps, duration, cfg)
        # (window, [(stream_path, crop_start, crop_end), ...])
        pending: list[tuple[OverlapWindow, list[tuple[Path, float, float]]]] = []
        crop_counter = 0

        # Phase 1: separator only. It stays resident across all windows, then is
        # unloaded before ECAPA is loaded for re-identification.
        for window, crops in planned:
            window_streams: list[tuple[Path, float, float]] = []
            for crop_start, crop_end in crops:
                crop = audio.apply_edge_fade(
                    audio.slice_samples(samples, sample_rate, crop_start, crop_end), sample_rate
                )
                if crop.size == 0:
                    continue
                crop_path = self.ctx.path("segments", f"_overlap_{crop_counter:03d}.wav")
                audio.write_wav(crop_path, crop, sample_rate)
                try:
                    stream_arrays = self._run_backend(crop_path)
                except StageDependencyError:
                    raise
                except Exception as exc:  # noqa: BLE001 - never lose the window
                    self.warn(f"separation failed for {crop_start:.2f}-{crop_end:.2f}s: {exc}")
                    stream_arrays = []
                for stream_index, array in enumerate(stream_arrays):
                    if array.size < int(cfg.min_clip_s * sample_rate):
                        continue
                    stream_path = self.ctx.path(
                        "segments", f"_stream_{crop_counter:03d}_{stream_index}.wav"
                    )
                    audio.write_wav(stream_path, array, sample_rate)
                    window_streams.append((stream_path, crop_start, crop_end))
                crop_counter += 1
            if window_streams:
                pending.append((window, window_streams))
            else:
                stats.windows_skipped += 1
                self._attribute_fallback(
                    samples, sample_rate, window, clips, diarization.turns
                )

        self.unload_model("tiger")
        self.unload_model("mossformer2")
        self.unload_model("sepformer")
        stats.windows_separated = len(pending)
        if not pending:
            return

        # Phase 2: the embedding model only, to re-identify the streams.
        voiceprints = {vp.speaker_id: vp for vp in diarization.voiceprints}
        all_paths = [path for _, streams in pending for path, _, _ in streams]
        if self.ctx.settings.diarization.embedding_backend == "wespeaker_onnx":
            vectors = self._embed_streams_onnx(all_paths)
        else:
            classifier = self.load_model(
                "ecapa",
                self._build_ecapa,
                hint="pip install speechbrain  # legacy re-identification",
            )
            vectors = self._embed_streams(classifier, all_paths)
        cursor = 0
        for window, streams in pending:
            count = len(streams)
            window_vectors = vectors[cursor : cursor + count]
            cursor += count
            candidates = [
                voiceprints[speaker_id]
                for speaker_id in window.speaker_ids
                if speaker_id in voiceprints
            ]
            if len(candidates) < count:
                candidates = list(voiceprints.values())
            mapping, unmatched = match_streams(window_vectors, candidates, cfg.min_match_similarity)
            stats.unmatched_streams += unmatched
            if unmatched:
                self.warn(
                    f"{unmatched} separated stream(s) in {window.start:.2f}-{window.end:.2f}s "
                    "matched below the voiceprint threshold"
                )
            for stream_index, (path, start, end) in enumerate(streams):
                speaker_id, score = mapping.get(stream_index, (window.speaker_ids[0], 0.0))
                stream_samples, stream_rate = audio.read_wav(path)
                clips.append(
                    self._write_clip(
                        stream_samples,
                        stream_rate,
                        speaker_id,
                        start,
                        end,
                        ClipSource.SEPARATED,
                        index=len(clips),
                        match_score=score,
                    )
                )
                Path(path).unlink(missing_ok=True)

    def _attribute_fallback(
        self,
        samples: np.ndarray,
        sample_rate: int,
        window: OverlapWindow,
        clips: list[SegmentClip],
        turns: Sequence,
    ) -> None:
        """Separation unavailable: keep the window audio under the dominant speaker."""
        weights: dict[str, float] = defaultdict(float)
        for turn in turns:
            if turn.speaker_id not in window.speaker_ids:
                continue
            span = min(turn.end, window.end) - max(turn.start, window.start)
            if span > 0:
                weights[turn.speaker_id] += span
        speaker_id = max(weights, key=lambda key: weights[key]) if weights else window.speaker_ids[0]
        clip = audio.apply_edge_fade(
            audio.slice_samples(samples, sample_rate, window.start, window.end), sample_rate
        )
        if clip.size == 0:
            return
        clips.append(
            self._write_clip(
                clip,
                sample_rate,
                speaker_id,
                window.start,
                window.end,
                ClipSource.CLEAN,
                index=len(clips),
            )
        )
        self.warn(
            f"overlap {window.start:.2f}-{window.end:.2f}s attributed to {speaker_id} "
            "without separation"
        )

    # -- backends -----------------------------------------------------------
    def _run_backend(self, path: Path) -> list[np.ndarray]:
        cfg = self.ctx.settings.separation
        if cfg.backend == "tiger":
            return self._run_tiger(path)
        if cfg.backend == "mossformer2":
            try:
                return self._run_mossformer(path)
            except StageDependencyError as exc:
                if not cfg.allow_backend_fallback:
                    raise
                self.warn(f"MossFormer2 unavailable ({exc}); falling back to SepFormer")
        return self._run_sepformer(path)

    def _run_tiger(self, path: Path) -> list[np.ndarray]:
        """TIGER-speech: spectrum[1,2,F,T] -> estimates[1,2,2,F,T] on ONNX.

        ONNX has no exporter for ``aten::stft``/``aten::istft``, so the graph is
        the mask network only. This method does the centred, reflect-padded
        periodic-hann STFT before it and the iSTFT after it, in NumPy.
        """
        cfg = self.ctx.settings.separation
        settings = self.ctx.settings
        onnx_path = settings.resolve_onnx(cfg.tiger_onnx_path, TIGER_ONNX)

        def _load() -> object:
            try:
                return create_cpu_session(onnx_path, settings.cpu_threads)
            except ORTModelMissingError as exc:
                raise StageDependencyError(str(exc)) from exc

        session = self.load_model("tiger", _load, hint=_TIGER_HINT)
        samples, sample_rate = audio.read_wav(path)
        if sample_rate != cfg.tiger_sample_rate:
            samples = audio.resample_audio(samples, sample_rate, cfg.tiger_sample_rate)
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        spectrum = stft_centered(samples, cfg.tiger_win, cfg.tiger_hop)
        spec_ri = np.stack([spectrum.real, spectrum.imag], axis=0)[None]
        estimates = self._tiger_blocks(  # [streams, 2, F, T]
            session, spec_ri, cfg.tiger_frames, cfg.tiger_overlap
        )
        streams = [
            istft_centered(
                estimates[index, 0] + 1j * estimates[index, 1],
                cfg.tiger_win,
                cfg.tiger_hop,
                samples.size,
            )
            for index in range(estimates.shape[0])
        ]
        self.metrics["tiger_crops"] = self.metrics.get("tiger_crops", 0.0) + 1.0
        return streams[: cfg.max_streams]

    def _tiger_blocks(
        self, session: object, spec_ri: np.ndarray, block: int, overlap: int
    ) -> np.ndarray:
        """Run the fixed-length mask net over blocks, crossfade in frequency.

        The exported graph has a constant time axis because TIGER pools it with
        ``adaptive_avg_pool1d``. Blocks overlap by ``overlap`` frames and a
        raised-cosine weight fades one estimate into the next.
        """
        total = spec_ri.shape[3]
        step = block - overlap
        blocks = max(1, 1 + int(np.ceil((total - block) / step)))
        length = (blocks - 1) * step + block
        padded = np.pad(
            spec_ri, ((0, 0), (0, 0), (0, 0), (0, length - total)), mode="edge"
        )
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(overlap) / max(overlap, 1))
        weight = np.ones(block, dtype=np.float32)
        if overlap:
            weight[:overlap] = ramp
            weight[-overlap:] = ramp[::-1]
        name = session.get_inputs()[0].name  # type: ignore[attr-defined]
        estimate_sum = None
        weight_sum = np.zeros(length, dtype=np.float32)
        for index in range(blocks):
            start = index * step
            chunk = padded[:, :, :, start : start + block].astype(np.float32)
            estimate = session.run(None, {name: chunk})[0][0]  # type: ignore[attr-defined]
            if estimate_sum is None:
                estimate_sum = np.zeros((*estimate.shape[:3], length), dtype=np.float64)
            estimate_sum[:, :, :, start : start + block] += estimate * weight
            weight_sum[start : start + block] += weight
        out = estimate_sum / np.maximum(weight_sum, 1e-6)
        return out[:, :, :, :total].astype(np.float32)

    def _run_mossformer(self, path: Path) -> list[np.ndarray]:
        clearvoice = optional_import("clearvoice", _MOSS_HINT)
        cfg = self.ctx.settings.separation
        runner = self.load_model(
            "mossformer2",
            lambda: clearvoice.ClearVoice(
                task="speech_separation", model_names=[cfg.mossformer_model]
            ),
            hint=_MOSS_HINT,
        )
        # MossFormer2_SS_16K already emits 16 kHz mono streams, matching the
        # canonical rate every downstream model expects.
        output = runner(input_path=str(path), online_write=False)
        return coerce_streams(output)[: cfg.max_streams]

    def _run_sepformer(self, path: Path) -> list[np.ndarray]:
        speechbrain = optional_import("speechbrain.inference.separation", _SEPFORMER_HINT)
        cfg = self.ctx.settings.separation
        separator = self.load_model(
            "sepformer",
            lambda: speechbrain.SepformerSeparation.from_hparams(
                source=cfg.sepformer_model,
                savedir=str(self.ctx.settings.model_cache_dir / "sepformer"),
                run_opts={"device": self.ctx.settings.device},
            ),
            hint=_SEPFORMER_HINT,
        )
        estimates = separator.separate_file(path=str(path))
        array = estimates[0].detach().cpu().numpy()
        target_rate = self.ctx.settings.audio.target_sample_rate
        streams = [
            audio.resample_audio(
                np.ascontiguousarray(array[:, index], dtype=np.float32),
                cfg.sepformer_sample_rate,
                target_rate,
            )
            for index in range(array.shape[1])
        ]
        return streams[: cfg.max_streams]

    # -- helpers ------------------------------------------------------------
    def _build_wespeaker(self) -> object:
        cfg = self.ctx.settings.diarization
        settings = self.ctx.settings
        candidates: list[Path] = []
        if cfg.wespeaker_onnx_path is not None:
            candidates.append(settings.resolve_onnx(cfg.wespeaker_onnx_path, WESPEAKER_ONNX))
        candidates.extend(
            [
                settings.resolve_onnx(None, WESPEAKER_ONNX),
                settings.resolve_onnx(None, WESPEAKER_ONNX_FP32),
            ]
        )
        path = next((item for item in candidates if Path(item).is_file()), None)
        if path is None:
            raise StageDependencyError(
                f"ONNX artifact not found: {WESPEAKER_ONNX_FP32}. "
                "Export it first: python scripts/export_models_onnx.py --model wespeaker"
            )
        try:
            return create_cpu_session(path, settings.cpu_threads)
        except ORTModelMissingError as exc:
            raise StageDependencyError(str(exc)) from exc

    def _embed_streams_onnx(self, paths: Sequence[Path]) -> list[list[float]]:
        """WeSpeaker ResNet34-LM embedding per separated stream."""
        session = self.load_model(
            "wespeaker",
            self._build_wespeaker,
            hint="onnxruntime + scripts/export_models_onnx.py --model wespeaker",
        )
        name = session.get_inputs()[0].name  # type: ignore[attr-defined]
        vectors: list[list[float]] = []
        for path in paths:
            samples, sample_rate = audio.read_wav(path)
            samples = audio.resample_audio(samples, sample_rate, _WESPEAKER_RATE)
            # Same contract as the diarization stage: Kaldi fbank on the
            # ×32768 waveform, mean removed over time, fed [1, frames, 80].
            features = fbank(
                samples * 32768.0,
                _WESPEAKER_RATE,
                n_mels=80,
                frame_len=400,
                frame_shift=160,
                n_fft=512,
                window="hamming",
                preemphasis=0.97,
            )
            features = features - features.mean(axis=0, keepdims=True)
            if features.shape[0] < 10:
                features = np.pad(features, ((0, 10 - features.shape[0]), (0, 0)))
            raw = session.run(  # type: ignore[attr-defined]
                None, {name: features[None].astype(np.float32)}
            )[0]
            vector = np.asarray(raw, dtype=np.float32).reshape(-1)
            vectors.append(l2_normalize(vector.tolist()))
        self.unload_model("wespeaker")
        return vectors

    def _build_ecapa(self) -> object:
        speechbrain = optional_import("speechbrain.inference.speaker", "pip install speechbrain")
        cfg = self.ctx.settings.diarization
        savedir = self.ctx.settings.model_cache_dir / "ecapa"
        savedir.mkdir(parents=True, exist_ok=True)
        return speechbrain.EncoderClassifier.from_hparams(
            source=cfg.embedding_model,
            savedir=str(savedir),
            run_opts={"device": self.ctx.settings.device},
        )

    def _embed_streams(self, classifier: object, paths: Sequence[Path]) -> list[list[float]]:
        torch = optional_import("torch", "pip install torch")
        target_rate = self.ctx.settings.audio.target_sample_rate
        vectors: list[list[float]] = []
        batch_size = 8
        for offset in range(0, len(paths), batch_size):
            batch_paths = paths[offset : offset + batch_size]
            tensors = []
            for path in batch_paths:
                samples, sample_rate = audio.read_wav(path)
                samples = audio.resample_audio(samples, sample_rate, target_rate)
                tensors.append(torch.from_numpy(np.ascontiguousarray(samples)))
            batch = torch.stack(tensors).to(self.ctx.settings.device)
            with torch.inference_mode():
                embeddings = classifier.encode_batch(batch)
            matrix = embeddings.reshape(len(batch_paths), -1).detach().cpu().numpy()
            vectors.extend(l2_normalize(row.tolist()) for row in matrix)
        return vectors

    def _write_clip(
        self,
        clip: np.ndarray,
        sample_rate: int,
        speaker_id: str,
        start: float,
        end: float,
        source: ClipSource,
        *,
        index: int,
        match_score: float | None = None,
        filename: str | None = None,
    ) -> SegmentClip:
        faded = audio.apply_edge_fade(clip, sample_rate)
        path = self.ctx.path("segments", filename or f"seg_{index:05d}_{speaker_id}.wav")
        audio.write_wav(path, faded, sample_rate)
        return SegmentClip(
            index=index,
            speaker_id=speaker_id,
            start=round(start, 3),
            end=round(end, 3),
            path=str(path),
            sample_rate=sample_rate,
            source=source,
            match_score=match_score,
            speech_ratio=round(voiced_ratio(faded, sample_rate), 4),
        )
