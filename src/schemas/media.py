"""Audio asset contracts shared by ingest, denoise and assembly."""

from __future__ import annotations

from pydantic import Field

from src.schemas.base import ContractModel


class AudioAsset(ContractModel):
    """A concrete, on-disk PCM WAV we are willing to hand to a model."""

    path: str
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    duration_s: float = Field(gt=0)
    codec: str | None = None
    bit_depth: int | None = None
    size_bytes: int | None = Field(default=None, ge=0)

    @property
    def is_canonical(self) -> bool:
        return self.sample_rate == 16_000 and self.channels == 1 and self.codec == "pcm_s16le"

    @property
    def is_mono_pcm(self) -> bool:
        """Mono PCM16 at any rate: ingest's 48 kHz asset is valid for Stage 2."""
        return self.channels == 1 and self.codec == "pcm_s16le"


class LoudnessMeasurement(ContractModel):
    """Result of the EBU R128 analysis pass."""

    input_i: float | None = None
    input_tp: float | None = None
    input_lra: float | None = None
    input_thresh: float | None = None
    target_offset: float | None = None


class IngestResult(ContractModel):
    asset: AudioAsset
    source_path: str
    source_asset: AudioAsset | None = None
    loudnorm: LoudnessMeasurement | None = None
    warnings: list[str] = Field(default_factory=list)


class DenoiseResult(ContractModel):
    """Stage 2 output: MossFormer2_SE_48K -> 16 kHz canonical WAV."""

    asset: AudioAsset
    input_path: str
    vocals_path: str | None = None
    denoised_path: str | None = None
    denoise_backend: str | None = None
    enhanced_path: str | None = None
    onnx_model: str | None = None
    mossformer_applied: bool = False
    demucs_model: str | None = None
    vocals_energy_ratio: float | None = Field(default=None, ge=0, le=1)
    # False when the vocals stem kept nearly the whole mix: Demucs removed
    # nothing, so a background bed or a second room voice is still in the audio.
    demucs_effective: bool | None = None
    deepfilter_applied: bool = False
    warnings: list[str] = Field(default_factory=list)


class AudioTrack(ContractModel):
    """One silence-padded, timeline-preserving speaker track."""

    speaker_id: str
    path: str
    duration_s: float = Field(gt=0)
    sample_rate: int = Field(gt=0)
    peak_dbfs: float | None = None
    rms_dbfs: float | None = None
    speech_ratio: float | None = Field(default=None, ge=0, le=1)


class TrackManifest(ContractModel):
    tracks: list[AudioTrack]
    duration_s: float = Field(gt=0)
    sample_rate: int = Field(gt=0)
    total_speakers: int = Field(ge=0)

    @property
    def track_paths(self) -> dict[str, str]:
        return {track.speaker_id: track.path for track in self.tracks}
