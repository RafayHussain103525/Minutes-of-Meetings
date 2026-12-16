"""One CPU ONNX Runtime session factory for every audio model.

All CPU stages load through :func:`create_cpu_session` so the threading and
memory settings cannot drift apart:

* ``CPUExecutionProvider`` only. A GPU provider on a 12-core host would move
  the model off the CPU without telling anyone.
* ``intra_op_num_threads`` comes from ``AI_CPU_THREADS`` (default 12) and is
  read *here*, not from ``OMP_NUM_THREADS`` alone.
* ``inter_op_num_threads = 1`` and sequential execution: one model must use all
  cores on one stream, not run two operators on half the cores each.
* The memory arena and memory reuse stay enabled. On a 32 GB box they cut the
  allocation churn of a 4 s window loop, and :mod:`src.pipeline.vram` is what
  guarantees one model at a time.

The export step is :mod:`scripts.export_models_onnx`. When an artifact is
missing the error names the file and the command that creates it, because a
bare ``NoSuchFile`` in the middle of a meeting is not actionable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULT_CPU_THREADS = 12
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
EXPORT_HINT = "python scripts/export_models_onnx.py"


class ORTUnavailableError(RuntimeError):
    """onnxruntime is not installed in this image."""


class ORTModelMissingError(FileNotFoundError):
    """The ONNX artifact has not been exported yet."""


def cpu_threads(default: int = DEFAULT_CPU_THREADS) -> int:
    """Threads per model session: ``AI_CPU_THREADS``, clamped to 1..64."""
    raw = os.getenv("AI_CPU_THREADS", str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    return max(1, min(64, value))


def configure_thread_env(threads: int | None = None) -> int:
    """Give NumPy / BLAS / PyTorch fallback ops the same thread budget.

    ``setdefault`` on purpose: an operator who sets ``OMP_NUM_THREADS`` on the
    container keeps that value. The default matters because an unset BLAS
    thread pool ignores ``intra_op_num_threads`` and oversubscribes 12 cores.
    """
    count = threads if threads is not None else cpu_threads()
    for name in THREAD_ENV_VARS:
        os.environ.setdefault(name, str(count))
    return count


def _onnxruntime() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - image dependency
        raise ORTUnavailableError(
            "onnxruntime is not installed; pip install onnxruntime "
            "(the CPU image already ships it)"
        ) from exc
    return ort


def cpu_session_options(threads: int | None = None) -> Any:
    """SessionOptions shared by :func:`create_cpu_session` and optimum."""
    ort = _onnxruntime()
    count = threads if threads is not None else cpu_threads()
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(count)
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_mem_reuse = True
    options.enable_cpu_mem_arena = True
    return options


def _resolve(onnx_path: str | Path) -> Path:
    path = Path(onnx_path)
    if not path.is_file():
        raise ORTModelMissingError(
            f"ONNX artifact not found: {path}. Export it first: {EXPORT_HINT}"
        )
    return path


def create_cpu_session(onnx_path: str | Path, threads: int | None = None) -> Any:
    """Load one model on the CPU with the pipeline's fixed thread budget."""
    ort = _onnxruntime()
    path = _resolve(onnx_path)
    count = threads if threads is not None else cpu_threads()
    options = cpu_session_options(count)
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ORTUnavailableError(
            f"{path.name} loaded providers {session.get_providers()}, "
            "expected CPUExecutionProvider only"
        )
    return session


def session_metrics(session: Any) -> dict[str, float]:
    """Thread count and provider, for the stage report and the smoke test."""
    options = getattr(session, "_sess_options", None) or getattr(session, "sess_options", None)
    intra = getattr(options, "intra_op_num_threads", None) if options is not None else None
    return {
        "intra_op_threads": float(intra if intra is not None else cpu_threads()),
        "inter_op_threads": float(getattr(options, "inter_op_num_threads", 1) or 1),
    }
