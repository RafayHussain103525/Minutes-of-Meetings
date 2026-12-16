"""Cross-cutting contracts: stage identity, status and execution reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import Field

from src.schemas.base import ContractModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class StageName(str, Enum):
    """The seven pipeline stages, in DAG order."""

    INGEST = "ingest"
    DENOISE = "denoise"
    DIARIZE = "diarize"
    SEPARATE = "separate"
    ASSEMBLE = "assemble"
    TRANSCRIBE = "transcribe"
    LLM_POSTPROCESS = "llm_postprocess"

    @property
    def order(self) -> int:
        return list(StageName).index(self)


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    # Stage ran but with a documented limitation (e.g. separation skipped).
    DEGRADED = "degraded"
    FAILED = "failed"
    SKIPPED = "skipped"


class StageReport(ContractModel):
    """What happened during one stage run — persisted next to its artifact."""

    stage: StageName
    status: StageStatus
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    duration_s: float | None = Field(default=None, ge=0)
    models_loaded: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    artifact: str | None = None
    gpu_peak_mb: float | None = Field(default=None, ge=0)

    @property
    def ok(self) -> bool:
        return self.status in (StageStatus.SUCCEEDED, StageStatus.DEGRADED, StageStatus.SKIPPED)
