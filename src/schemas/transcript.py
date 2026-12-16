"""Stage 6/7 contracts: ASR output and the merged dialogue timeline."""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from src.schemas.base import ContractModel
from src.schemas.common import utcnow


class WordToken(ContractModel):
    word: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    probability: float | None = Field(default=None, ge=0, le=1)


class TranscriptSegment(ContractModel):
    segment_id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = Field(default=None, ge=0, le=1)
    compression_ratio: float | None = None
    # Set when any confidence signal fails (log-probability, no_speech_prob or
    # the word probabilities); ``confidence_reason`` names which one. The text
    # is kept verbatim — downstream may repair it, never silently drop it.
    low_confidence: bool = False
    confidence_reason: str | None = None
    words: list[WordToken] = Field(default_factory=list)


class SpeakerTranscript(ContractModel):
    speaker_id: str
    audio_path: str
    language: str | None = None
    segments: list[TranscriptSegment] = Field(default_factory=list)
    mean_logprob: float | None = None
    low_confidence_segments: int = Field(default=0, ge=0)

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments).strip()


class RawTranscript(ContractModel):
    audio_path: str
    duration_s: float = Field(gt=0)
    asr_model: str
    compute_type: str
    language: str | None = None
    hotwords: list[str] = Field(default_factory=list)
    initial_prompt: str | None = None
    tracks: list[SpeakerTranscript] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def segment_count(self) -> int:
        return sum(len(track.segments) for track in self.tracks)


class DialogueTurn(ContractModel):
    turn_id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    speaker_id: str
    # Verbatim ASR output in native script (Urdu / Latin / mixed).
    text_native: str
    # Filled by Stage 7: the built-in rule-based transliterator always fills it,
    # then LLM pass 1 replaces it when the model server is reachable.
    text_roman: str | None = None
    # Who wrote text_roman: "rule" (no model) or "llm".
    text_roman_source: str | None = None
    avg_logprob: float | None = None
    low_confidence: bool = False
    overlap: bool = False
    simultaneous: bool = False


class MergedDialogue(ContractModel):
    audio_path: str
    duration_s: float = Field(gt=0)
    speakers: list[str] = Field(default_factory=list)
    turns: list[DialogueTurn] = Field(default_factory=list)
    overlap_turns: int = Field(default=0, ge=0)
    low_confidence_turns: int = Field(default=0, ge=0)

    @property
    def romanised(self) -> bool:
        return all(turn.text_roman for turn in self.turns) if self.turns else False
