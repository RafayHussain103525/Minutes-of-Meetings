"""Stage 4 contracts: per-segment clips and separation statistics."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from src.schemas.base import ContractModel


class ClipSource(str, Enum):
    # Sliced straight out of the cleaned WAV (no neural separation).
    CLEAN = "clean"
    # Produced by MossFormer2 / SepFormer inside an overlap window.
    SEPARATED = "separated"


class SegmentClip(ContractModel):
    """One speaker-attributed slice of the meeting, already written to disk."""

    index: int = Field(ge=0)
    speaker_id: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    path: str
    sample_rate: int = Field(default=16_000, gt=0)
    source: ClipSource = ClipSource.CLEAN
    # Cosine similarity to the Stage 3 voiceprint (separated clips only).
    match_score: float | None = Field(default=None, ge=-1, le=1)
    speech_ratio: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> SegmentClip:
        if self.end <= self.start:
            raise ValueError("clip end must be greater than start")
        return self

    @property
    def duration_s(self) -> float:
        return self.end - self.start


class SeparationStats(ContractModel):
    total_clips: int = Field(default=0, ge=0)
    clean_clips: int = Field(default=0, ge=0)
    separated_clips: int = Field(default=0, ge=0)
    overlap_windows: int = Field(default=0, ge=0)
    windows_separated: int = Field(default=0, ge=0)
    windows_skipped: int = Field(default=0, ge=0)
    unmatched_streams: int = Field(default=0, ge=0)
    separated_audio_s: float = Field(default=0.0, ge=0)
    separated_audio_ratio: float = Field(default=0.0, ge=0, le=1)


class SeparationResult(ContractModel):
    audio_path: str
    duration_s: float = Field(gt=0)
    backend: str
    clips: list[SegmentClip] = Field(default_factory=list)
    stats: SeparationStats = Field(default_factory=SeparationStats)
    warnings: list[str] = Field(default_factory=list)
