"""Stage 3 contracts: diarization turns, overlap windows, voiceprints."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_validator

from src.schemas.base import ContractModel
from src.schemas.common import utcnow


class DiarizationTurn(ContractModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    speaker_id: str
    overlap: bool = False
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> DiarizationTurn:
        if self.end <= self.start:
            raise ValueError(f"turn end ({self.end}) must be greater than start ({self.start})")
        return self

    @property
    def duration_s(self) -> float:
        return self.end - self.start


class OverlapWindow(ContractModel):
    """A span where two or more speakers are active simultaneously."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    speaker_ids: list[str] = Field(min_length=2)

    @model_validator(mode="after")
    def _ordered(self) -> OverlapWindow:
        if self.end <= self.start:
            raise ValueError("overlap window end must be greater than start")
        return self

    @property
    def duration_s(self) -> float:
        return self.end - self.start


class Voiceprint(ContractModel):
    """L2-normalised speaker embedding, used to re-identify separated streams."""

    speaker_id: str
    embedding: list[float] = Field(min_length=1)
    backend: str
    model_id: str
    segment_count: int = Field(default=0, ge=0)
    speech_s: float = Field(default=0.0, ge=0)
    cohesion: float | None = Field(default=None, ge=-1, le=1)

    @property
    def dimension(self) -> int:
        return len(self.embedding)


class SpeakerProfile(ContractModel):
    speaker_id: str
    turn_count: int = Field(default=0, ge=0)
    speech_s: float = Field(default=0.0, ge=0)
    overlap_turn_count: int = Field(default=0, ge=0)


class DiarizationResult(ContractModel):
    audio_path: str
    duration_s: float = Field(gt=0)
    sample_rate: int = Field(gt=0)
    speakers: list[SpeakerProfile] = Field(default_factory=list)
    turns: list[DiarizationTurn] = Field(default_factory=list)
    # pyannote 4's exclusive pass: every second belongs to at most one speaker.
    # Kept next to ``turns`` (which may overlap) so Stage 6 can align each word
    # to the speaker who was actually talking.
    exclusive_turns: list[DiarizationTurn] = Field(default_factory=list)
    overlaps: list[OverlapWindow] = Field(default_factory=list)
    voiceprints: list[Voiceprint] = Field(default_factory=list)
    # Speakers absorbed by the pyannote merge guard (tiny/low-cohesion clusters).
    # Reported explicitly so a suppressed speaker is never a silent drop.
    suppressed_speakers: list[str] = Field(default_factory=list)
    # Per-speaker voiceprint cohesion on the surviving speakers.
    speaker_cohesion: dict[str, float] = Field(default_factory=dict)
    embedding_backend: str = "ecapa"
    embedding_model: str | None = None
    diarization_backend: str = "pyannote"
    pyannote_model: str | None = None
    speech_s: float = Field(default=0.0, ge=0)
    speech_ratio: float = Field(default=0.0, ge=0, le=1)
    overlap_ratio: float = Field(default=0.0, ge=0, le=1)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def speaker_ids(self) -> list[str]:
        return [profile.speaker_id for profile in self.speakers]

    def turns_for(self, speaker_id: str) -> list[DiarizationTurn]:
        return [turn for turn in self.turns if turn.speaker_id == speaker_id]

    def voiceprint_for(self, speaker_id: str) -> Voiceprint | None:
        return next((vp for vp in self.voiceprints if vp.speaker_id == speaker_id), None)
