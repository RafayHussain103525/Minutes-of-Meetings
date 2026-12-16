"""SQLAlchemy persistence for job state (Postgres in compose, SQLite locally)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from typing import Any

from sqlalchemy import JSON, DateTime, Float, String, Text, create_engine, desc, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from config.settings import Settings, get_settings
from src.schemas.common import StageName, StageReport, utcnow
from src.schemas.jobs import JobRecord, JobStatus
from src.utils.logging import get_logger

log = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED.value, index=True)
    source_filename: Mapped[str] = mapped_column(String(512))
    source_path: Mapped[str] = mapped_column(Text)
    work_dir: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
    current_stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    artifacts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    stages: Mapped[list[Any]] = mapped_column(JSON, default=list)


def _to_record(row: JobRow) -> JobRecord:
    return JobRecord(
        id=row.id,
        status=JobStatus(row.status),
        source_filename=row.source_filename,
        source_path=row.source_path,
        work_dir=row.work_dir,
        created_at=row.created_at,
        updated_at=row.updated_at,
        current_stage=StageName(row.current_stage) if row.current_stage else None,
        progress=row.progress,
        error=row.error,
        artifacts=dict(row.artifacts or {}),
        stages=[StageReport.model_validate(stage) for stage in (row.stages or [])],
    )


class JobRepository:
    """All job mutations live here so the API and worker stay thin."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, record: JobRecord) -> JobRecord:
        row = JobRow(
            id=record.id,
            status=record.status.value,
            source_filename=record.source_filename,
            source_path=record.source_path,
            work_dir=record.work_dir,
            created_at=record.created_at,
            updated_at=record.updated_at,
            current_stage=record.current_stage.value if record.current_stage else None,
            progress=record.progress,
            error=record.error,
            artifacts=record.artifacts,
            stages=[stage.model_dump(mode="json") for stage in record.stages],
        )
        self.session.add(row)
        self.session.commit()
        return _to_record(row)

    def get(self, job_id: str) -> JobRecord | None:
        row = self.session.get(JobRow, job_id)
        return _to_record(row) if row else None

    def list(self, limit: int = 50, status: JobStatus | None = None) -> list[JobRecord]:
        statement = select(JobRow).order_by(desc(JobRow.created_at)).limit(max(1, min(limit, 500)))
        if status is not None:
            statement = statement.where(JobRow.status == status.value)
        return [_to_record(row) for row in self.session.scalars(statement)]

    def update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        current_stage: StageName | None = None,
        progress: float | None = None,
        error: str | None = None,
        clear_error: bool = False,
        artifacts: dict[str, str] | None = None,
        stages: list[dict[str, Any]] | None = None,
    ) -> JobRecord | None:
        row = self.session.get(JobRow, job_id)
        if row is None:
            return None
        if status is not None:
            row.status = status.value
        if current_stage is not None:
            row.current_stage = current_stage.value
        if progress is not None:
            row.progress = max(0.0, min(1.0, float(progress)))
        if clear_error:
            row.error = None
        if error is not None:
            row.error = error
        if artifacts is not None:
            row.artifacts = artifacts
        if stages is not None:
            row.stages = stages
        row.updated_at = utcnow()
        self.session.commit()
        return _to_record(row)


@lru_cache(maxsize=4)
def _engine(url: str, echo: bool) -> Engine:
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, echo=echo, pool_pre_ping=True, future=True, connect_args=connect_args)


def get_engine(settings: Settings | None = None) -> Engine:
    settings = settings or get_settings()
    if settings.database.url.startswith("sqlite"):
        settings.data_dir.mkdir(parents=True, exist_ok=True)
    return _engine(settings.database.url, settings.database.echo)


def init_db(settings: Settings | None = None) -> None:
    Base.metadata.create_all(get_engine(settings))


@contextmanager
def session_scope(settings: Settings | None = None) -> Iterator[Session]:
    factory = sessionmaker(bind=get_engine(settings), expire_on_commit=False, future=True)
    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
