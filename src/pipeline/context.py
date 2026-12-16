"""Job-scoped execution context: paths, artifacts, VRAM and progress."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from config.settings import Settings
from src.pipeline.vram import VRAMManager
from src.schemas.common import StageName, StageReport, StageStatus
from src.utils.io import write_json
from src.utils.logging import get_logger
from src.utils.storage import StorageBackend, build_storage

log = get_logger("src.pipeline")

ProgressCallback = Callable[[StageName, StageStatus, float], None]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

ARTIFACT_LAYOUT = ("work", "segments", "tracks", "stages")


@dataclass
class PipelineContext:
    """Everything a stage is allowed to know about the running job."""

    settings: Settings
    job_id: str
    source_path: Path
    work_dir: Path
    resume: bool = True
    progress_cb: ProgressCallback | None = None
    storage: StorageBackend | None = None
    # Built in __post_init__; Any keeps the dataclass signature simple.
    vram: Any = field(default=None, repr=False)

    artifacts: dict[str, str] = field(default_factory=dict)
    reports: list[StageReport] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.source_path = Path(self.source_path).expanduser()
        self.work_dir = Path(self.work_dir).expanduser()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        for name in ARTIFACT_LAYOUT:
            (self.work_dir / name).mkdir(parents=True, exist_ok=True)
        if self.vram is None:
            self.vram = VRAMManager(device=self.settings.device, strict=self.settings.strict_vram)
        if self.storage is None:
            self.storage = build_storage(self.settings)
        log.info("job.context_ready", job_id=self.job_id, work_dir=str(self.work_dir))

    # -- paths --------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        return self.work_dir.joinpath(*parts)

    def artifact_path(self, name: str) -> Path:
        return self.work_dir / name

    def artifact_relpath(self, name: str) -> str | None:
        path = self.artifact_path(name)
        return path.relative_to(self.work_dir).as_posix() if path.is_file() else None

    def artifact_exists(self, name: str) -> bool:
        path = self.artifact_path(name)
        return path.is_file() and path.stat().st_size > 2

    # -- artifacts ----------------------------------------------------------
    def save_artifact(self, name: str, artifact: BaseModel) -> Path:
        path = write_json(self.artifact_path(name), artifact)
        self.artifacts[name] = str(path)
        if self.storage is not None:
            try:
                self.storage.put_file(path, f"jobs/{self.job_id}/{name}")
            except Exception as exc:  # pragma: no cover - object store dependent
                log.warning("artifact.mirror_failed", artifact=name, error=str(exc))
        log.info("artifact.saved", artifact=name, bytes=path.stat().st_size)
        return path

    def load_artifact(self, name: str, schema: type[SchemaT]) -> SchemaT:
        path = self.artifact_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"missing prerequisite artifact {name!r} in {self.work_dir}")
        return schema.model_validate_json(path.read_text(encoding="utf-8"))

    # -- reporting ----------------------------------------------------------
    def record_stage_report(self, report: StageReport) -> None:
        self.reports.append(report)
        write_json(self.path("stages", f"{report.stage.value}.json"), report)

    def notify(self, stage: StageName, status: StageStatus, progress: float) -> None:
        if self.progress_cb is None:
            return
        try:
            self.progress_cb(stage, status, progress)
        except Exception as exc:  # the DB is never allowed to kill a GPU job
            log.warning("progress_callback_failed", stage=stage.value, error=str(exc))

    @staticmethod
    def progress_for(stage: StageName) -> float:
        return round((stage.order + 1) / len(StageName), 4)

    @property
    def completed_stage_count(self) -> int:
        return sum(1 for report in self.reports if report.ok)
