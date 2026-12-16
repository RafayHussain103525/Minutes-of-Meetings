"""Stage interface: one model family at a time, one artifact per stage."""

from __future__ import annotations

import importlib
import time
from abc import ABC, abstractmethod
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, ClassVar, TypeVar

from pydantic import BaseModel

from src.schemas.common import StageName, StageReport, StageStatus, utcnow
from src.utils.logging import get_logger, log_context

if TYPE_CHECKING:
    from src.pipeline.context import PipelineContext

log = get_logger(__name__)

ModelT = TypeVar("ModelT")


class StageError(RuntimeError):
    """A stage could not complete."""


class StageDependencyError(StageError):
    """A required optional dependency / weight is missing."""


def optional_import(module: str, hint: str) -> ModuleType:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise StageDependencyError(f"optional dependency {module!r} is unavailable. {hint}") from exc


class BaseStage(ABC):
    """Template method: lease GPU -> execute -> persist -> release.

    Subclasses implement :meth:`execute` and load models through
    :meth:`load_model`, which guarantees they are unloaded at stage end.
    """

    name: ClassVar[StageName]
    artifact_name: ClassVar[str] = ""
    heavy_models: ClassVar[tuple[str, ...]] = ()
    requires_gpu: ClassVar[bool] = False

    def __init__(self, ctx: PipelineContext) -> None:
        self.ctx = ctx
        self.log = log
        self.warnings: list[str] = []
        self.metrics: dict[str, float] = {}
        self._models: dict[str, Any] = {}

    # -- subclass API -------------------------------------------------------
    @abstractmethod
    def execute(self) -> BaseModel:
        """Do the work and return the stage artifact."""

    def degraded_fallback(self, exc: StageDependencyError) -> BaseModel | None:
        """Return an artifact to use when a dependency is missing and
        ``settings.allow_degraded_stages`` is set. Default: fail."""
        return None

    # -- helpers for subclasses --------------------------------------------
    def warn(self, message: str) -> None:
        self.warnings.append(message)
        self.log.warning("stage.warning", warning=message)

    def load_model(self, key: str, loader: Callable[[], ModelT], hint: str = "") -> ModelT:
        """Load and register a model, reusing it only within this stage."""
        if key in self._models:
            return self._models[key]
        try:
            model = loader()
        except ImportError as exc:
            raise StageDependencyError(
                f"could not load {key!r}: {exc}. {hint}".strip()
            ) from exc
        self._models[key] = model
        self.ctx.vram.register(key, model)
        self.log.info("model.loaded", model=key)
        return model

    def unload_model(self, key: str) -> None:
        """Free one model *inside* a stage, before loading the next one.

        Stages 2 and 4 each need two model families in sequence (Demucs then
        DeepFilterNet, separator then ECAPA); this keeps them from ever being
        resident together.
        """
        if self._models.pop(key, None) is None:
            return
        self.ctx.vram.deregister(key)
        self.ctx.vram.purge(reason=f"{self.name.value}.unload:{key}")
        self.log.info("model.unloaded", model=key)

    def release_models(self) -> None:
        """Drop references and reclaim VRAM. Called automatically."""
        if self._models:
            self.log.info("model.release", models=sorted(self._models))
        self._models.clear()
        self.ctx.vram.release(reason=f"{self.name.value}.end")

    # -- internals ----------------------------------------------------------
    def is_complete(self) -> bool:
        return bool(self.artifact_name) and self.ctx.artifact_exists(self.artifact_name)

    def run(self) -> StageReport:
        started_at = utcnow()
        started = time.perf_counter()
        report = StageReport(stage=self.name, status=StageStatus.RUNNING, started_at=started_at)
        self.ctx.notify(self.name, StageStatus.RUNNING, 0.0)

        with log_context(job_id=self.ctx.job_id, stage=self.name.value):
            self.log.info("stage.start", artifact=self.artifact_name or None)
            try:
                with self.ctx.vram.lease(self.name.value, self.heavy_models):
                    artifact = self.execute()
                    self.ctx.vram.capture_peak()
                    if self.artifact_name:
                        self.ctx.save_artifact(self.artifact_name, artifact)
                    self.release_models()
                report.status = StageStatus.DEGRADED if self.warnings else StageStatus.SUCCEEDED
            except StageDependencyError as exc:
                fallback = self.degraded_fallback(exc)
                if fallback is not None and self.ctx.settings.allow_degraded_stages:
                    if self.artifact_name:
                        self.ctx.save_artifact(self.artifact_name, fallback)
                    self.warn(str(exc))
                    self.release_models()
                    report.status = StageStatus.DEGRADED
                else:
                    self.release_models()
                    report.status = StageStatus.FAILED
                    report.error = str(exc)
                    self.log.error("stage.dependency_missing", error=str(exc))
            except Exception as exc:  # noqa: BLE001 - stage boundary must record everything
                self.release_models()
                report.status = StageStatus.FAILED
                report.error = f"{type(exc).__name__}: {exc}"
                self.log.exception("stage.failed", error=str(exc))
            finally:
                report.finished_at = utcnow()
                report.duration_s = round(time.perf_counter() - started, 3)
                report.models_loaded = list(self.heavy_models)
                report.warnings = list(self.warnings)
                report.metrics = dict(self.metrics)
                report.gpu_peak_mb = self.ctx.vram.last_peak_mb
                report.artifact = (
                    self.ctx.artifact_relpath(self.artifact_name) if self.artifact_name else None
                )
                # The lease has already released every model; record what the
                # process still holds so the 32 GB budget is auditable.
                rss = self.ctx.vram.snapshot().rss_mb
                if rss is not None:
                    report.metrics["rss_mb"] = round(rss, 1)
                self.ctx.record_stage_report(report)
                self.ctx.notify(
                    self.name,
                    report.status,
                    self.ctx.progress_for(self.name),
                )
                self.log.info(
                    "stage.end",
                    status=report.status.value,
                    duration_s=report.duration_s,
                    warnings=len(report.warnings),
                )
        return report
