"""Stage 1 - ingestion and standardisation.

Any container/codec in, one asset out: 48 kHz, mono, 16-bit PCM WAV, gently
levelled (dynaudnorm) then EBU R128 normalised (two-pass loudnorm when the
measurement parses, single pass otherwise). 48 kHz is deliberate: Stage 2's
MossFormer2_SE_48K needs full-band input. Stage 2 resamples to 16 kHz for every
later model. No GPU, no model.
"""

from __future__ import annotations

from pathlib import Path

from src.schemas.common import StageName
from src.schemas.media import AudioAsset, IngestResult
from src.stages.base import BaseStage, StageError
from src.utils import audio


class IngestStage(BaseStage):
    name = StageName.INGEST
    artifact_name = "ingest.json"
    requires_gpu = False

    def execute(self) -> IngestResult:
        settings = self.ctx.settings
        source = Path(self.ctx.source_path)

        if not source.is_file():
            raise StageError(f"input file not found: {source}")
        suffix = source.suffix.lower()
        if suffix not in settings.audio.allowed_suffixes:
            raise StageError(
                f"unsupported container {suffix!r}; allowed: {list(settings.audio.allowed_suffixes)}"
            )

        try:
            info = audio.probe_media(source, settings.audio)
        except audio.AudioError as exc:
            raise StageError(str(exc)) from exc
        if not info.has_audio:
            raise StageError(f"no audio stream in {source.name}")
        if info.duration_s <= 0:
            raise StageError(f"zero-length audio stream in {source.name}")
        limit_s = settings.audio.max_input_duration_s
        if limit_s > 0 and info.duration_s > limit_s:
            raise StageError(
                f"input is {info.duration_s / 3600:.1f}h, limit is "
                f"{limit_s / 3600:.1f}h"
            )

        self.metrics.update(
            source_duration_s=round(info.duration_s, 3),
            source_sample_rate=float(info.sample_rate),
            source_channels=float(info.channels),
        )

        measured = None
        try:
            measured = audio.measure_loudness(source, settings.audio)
        except audio.AudioError as exc:
            self.warn(f"loudness analysis failed ({exc}); using single-pass loudnorm")
        if measured is None:
            self.warn("loudnorm measurement unavailable; using single-pass loudnorm")
        else:
            self.metrics.update(
                input_lufs=measured.input_i or 0.0,
                input_true_peak_db=measured.input_tp or 0.0,
                input_lra_lu=measured.input_lra or 0.0,
            )

        destination = self.ctx.path("work", "normalized.wav")
        try:
            audio.standardise_audio(
                source,
                destination,
                settings.audio,
                measured,
                leveling=True,
                target_rate=settings.audio.denoise_sample_rate,
            )
            asset = audio.probe_asset(destination, settings.audio)
        except audio.AudioError as exc:
            raise StageError(f"standardisation failed: {exc}") from exc

        if not asset.is_mono_pcm:
            self.warn(
                f"standardised asset is not mono PCM16: {asset.sample_rate}Hz "
                f"{asset.channels}ch {asset.codec}"
            )
        self.metrics.update(
            duration_s=round(asset.duration_s, 3),
            size_mb=round((asset.size_bytes or 0) / (1024 * 1024), 2),
            output_sample_rate=float(asset.sample_rate),
        )

        source_asset = AudioAsset(
            path=str(source),
            sample_rate=info.sample_rate or 1,
            channels=info.channels or 1,
            duration_s=info.duration_s,
            codec=info.codec,
            bit_depth=int(info.bit_depth) if info.bit_depth else None,
            size_bytes=info.size_bytes,
        )
        return IngestResult(
            asset=asset,
            source_path=str(source),
            source_asset=source_asset,
            loudnorm=measured,
            warnings=list(self.warnings),
        )
