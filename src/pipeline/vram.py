"""Strict residency manager for GPU VRAM *and* CPU RAM.

Rule: exactly one stage may own the heavy models at a time, and a stage must
give the memory back *before* the next stage starts. Every model a stage loads
is registered here, and the lease refuses to close while models are still
referenced — a leaked session becomes a loud failure instead of an OOM three
stages later.

On the CPU box the same rule protects the 32 GB budget: stages 2-6 run one
ONNX session at a time, and every lease end drops the reference, runs
``gc.collect()`` and returns freed pages to the OS (``malloc_trim`` on Linux).
That is what leaves >= 24 GB free before Stage 7 loads Qwen3-32B.
"""

from __future__ import annotations

import gc
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

from src.utils.logging import get_logger

log = get_logger(__name__)

_MB = 1024.0 * 1024.0


class VRAMError(RuntimeError):
    """Base class for GPU residency violations."""


class VRAMConflictError(VRAMError):
    """A second stage tried to take the GPU while another stage still held it."""


def resident_memory_mb() -> float | None:
    """This process's resident set size in MB, or ``None`` when unavailable."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm", encoding="ascii") as handle:
                pages = int(handle.read().split()[1])
            return pages * os.sysconf("SC_PAGE_SIZE") / _MB
        if sys.platform == "win32":  # pragma: no cover - host specific
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            query = kernel32.K32GetProcessMemoryInfo
            query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            query.restype = wintypes.BOOL
            if query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / _MB
    except Exception:  # noqa: BLE001 - memory reporting must never fail a stage
        return None
    return None


def trim_memory() -> None:
    """Return freed heap pages to the OS where the libc allows it."""
    if not sys.platform.startswith("linux"):
        return
    try:  # pragma: no cover - glibc only
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 - musl has no malloc_trim
        return


@dataclass(frozen=True)
class MemorySnapshot:
    device: str = "cpu"
    allocated_mb: float | None = None
    reserved_mb: float | None = None
    rss_mb: float | None = None

    def as_metrics(self, prefix: str = "gpu") -> dict[str, float]:
        metrics: dict[str, float] = {}
        if self.allocated_mb is not None:
            metrics[f"{prefix}_allocated_mb"] = round(self.allocated_mb, 1)
        if self.reserved_mb is not None:
            metrics[f"{prefix}_reserved_mb"] = round(self.reserved_mb, 1)
        return metrics

    def cpu_metrics(self) -> dict[str, float]:
        """Process RSS, for the CPU stack's 32 GB budget."""
        if self.rss_mb is None:
            return {}
        return {"rss_mb": round(self.rss_mb, 1)}


class VRAMManager:
    def __init__(self, device: str = "cuda", strict: bool = True) -> None:
        self.device = device
        self.strict = strict
        self._owner: str | None = None
        self._models: dict[str, Any] = {}
        self._lease_models: tuple[str, ...] = ()
        self._lease_peak_mb: float | None = None
        self._peak_rss_mb: float | None = None
        self._torch: Any | None = None
        self._torch_probed = False

    # -- cuda access --------------------------------------------------------
    def _cuda(self) -> Any | None:
        """Return the torch module when a usable CUDA device exists, else None."""
        if self._torch_probed:
            return self._torch
        self._torch_probed = True
        if not str(self.device).startswith("cuda"):
            return None
        try:
            import torch
        except ImportError:
            log.warning("vram.torch_missing", device=self.device)
            return None
        if not torch.cuda.is_available():
            log.warning("vram.cuda_unavailable", device=self.device)
            return None
        self._torch = torch
        return torch

    def snapshot(self) -> MemorySnapshot:
        rss = resident_memory_mb()
        torch = self._cuda()
        if torch is None:
            return MemorySnapshot(device=self.device, rss_mb=rss)
        return MemorySnapshot(
            device=self.device,
            allocated_mb=torch.cuda.memory_allocated() / _MB,
            reserved_mb=torch.cuda.memory_reserved() / _MB,
            rss_mb=rss,
        )

    # -- residency ----------------------------------------------------------
    @property
    def owner(self) -> str | None:
        return self._owner

    @property
    def resident(self) -> tuple[str, ...]:
        return tuple(sorted(self._models))

    @property
    def last_peak_mb(self) -> float | None:
        return self._lease_peak_mb

    @property
    def peak_rss_mb(self) -> float | None:
        return self._peak_rss_mb

    def register(self, name: str, model: Any) -> None:
        if self._owner is None:
            raise VRAMError(f"model {name!r} registered outside a GPU lease")
        self._models[name] = model

    def deregister(self, name: str) -> None:
        """Forget a model the stage has already dropped."""
        self._models.pop(name, None)

    def capture_peak(self) -> None:
        snapshot = self.snapshot()
        current = snapshot.allocated_mb
        if current is not None:
            self._lease_peak_mb = max(self._lease_peak_mb or 0.0, current)
        if snapshot.rss_mb is not None:
            self._peak_rss_mb = max(self._peak_rss_mb or 0.0, snapshot.rss_mb)

    @contextmanager
    def lease(self, owner: str, models: Sequence[str] = ()) -> Iterator[VRAMManager]:
        if self._owner is not None:
            if self.strict:
                raise VRAMConflictError(
                    f"stage {owner!r} requested the GPU while {self._owner!r} still holds it"
                )
            log.warning("vram.preempt", owner=owner, previous=self._owner)
            self.release(reason="preempted")

        self._owner = owner
        self._lease_models = tuple(models)
        self._models = {}
        snapshot = self.snapshot()
        self._lease_peak_mb = snapshot.allocated_mb or 0.0
        log.info(
            "vram.lease.acquired",
            owner=owner,
            heavy_models=list(models),
            **snapshot.as_metrics(),
            **snapshot.cpu_metrics(),
        )
        try:
            yield self
        except BaseException:
            self.release(reason="stage-error")
            raise
        else:
            leftover = self.resident
            self.release(reason="lease-end")
            if leftover and self.strict:
                raise VRAMError(
                    f"stage {owner!r} finished with models still resident: {list(leftover)}"
                )
        finally:
            self.capture_peak()
            log.info(
                "vram.lease.released",
                owner=owner,
                peak_mb=round(self._lease_peak_mb or 0.0, 1),
                **self.snapshot().as_metrics(),
                **self.snapshot().cpu_metrics(),
            )

    def release(self, reason: str = "manual") -> None:
        """Drop every registered reference, then reclaim cached blocks."""
        had_models = tuple(self._models)
        self._models.clear()
        self._lease_models = ()
        self._owner = None
        self.purge(reason=reason)
        if had_models:
            log.debug("vram.models_dropped", models=list(had_models), reason=reason)

    def purge(self, reason: str = "stage-boundary") -> None:
        """Drop cyclic garbage, empty the CUDA cache, trim the CPU heap."""
        gc.collect()
        torch = self._cuda()
        if torch is not None:
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:  # pragma: no cover - driver dependent
                pass
        gc.collect()
        trim_memory()
        snapshot = self.snapshot()
        log.debug(
            "vram.purged",
            reason=reason,
            **snapshot.as_metrics(),
            **snapshot.cpu_metrics(),
        )
