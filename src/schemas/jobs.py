"""Job lifecycle contracts shared by the API, worker and orchestrator."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field

from src.schemas.base import ContractModel
from src.schemas.common import StageName, StageReport, utcnow
from src.schemas.mom import MinutesOfMeeting
from src.schemas.transcript import MergedDialogue


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobRecord(ContractModel):
    id: str
    status: JobStatus = JobStatus.QUEUED
    source_filename: str
    source_path: str
    work_dir: str
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    current_stage: StageName | None = None
    progress: float = Field(default=0.0, ge=0, le=1)
    error: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    stages: list[StageReport] = Field(default_factory=list)

    @property
    def finished(self) -> bool:
        return self.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED)


class JobFromUrl(ContractModel):
    """Import a recording that already lives online (Zoom cloud, Meet recording)."""

    url: str
    # Used when the URL has no usable file extension (share links often do not).
    filename: str | None = None
    # Bearer token for links that need auth (Zoom / Drive share links).
    access_token: str | None = None


class JobAccepted(ContractModel):
    job_id: str
    status: JobStatus
    detail: str = ""


class PipelineResult(ContractModel):
    """Everything a completed run produces."""

    job_id: str
    work_dir: str
    duration_s: float = Field(gt=0)
    speakers: list[str] = Field(default_factory=list)
    stages: list[StageReport] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    dialogue: MergedDialogue
    mom: MinutesOfMeeting
