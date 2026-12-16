"""Structured logging with per-job/per-stage context.

Deliberately stdlib-only: one JSON line per event on stdout, with ``job_id`` and
``stage`` attached from a ``ContextVar`` so every line of a worker run is
filterable without threading a logger through every call.

Call sites use keyword context (``log.info("stage.end", duration_s=1.2)``), which
plain :mod:`logging` does not support — :class:`BoundLogger` maps it onto
``extra`` and the formatter serialises it.
"""

from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Iterator

_CONTEXT: ContextVar[dict[str, Any]] = ContextVar("log_context", default={})

# Attributes every LogRecord already carries; anything else is a bound extra.
_STANDARD_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
    "asctime",
}

_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "boto3",
    "botocore",
    "s3transfer",
    "numba",
    "matplotlib",
    "speechbrain",
    "pyannote",
    "faster_whisper",
    "celery.utils.functional",
)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    return repr(value)


def _safe_extra(fields: dict[str, Any]) -> dict[str, Any]:
    """Never let a context key collide with a LogRecord attribute."""
    return {
        (f"{key}_" if key in _STANDARD_ATTRS else str(key)): _jsonable(value)
        for key, value in fields.items()
        if value is not None
    }


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(_jsonable(_CONTEXT.get()))
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = _jsonable(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """Human readable variant for local development."""

    def format(self, record: logging.LogRecord) -> str:
        context = _CONTEXT.get()
        prefix = " ".join(f"{key}={value}" for key, value in context.items())
        stamp = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%H:%M:%S")
        base = f"{stamp} {record.levelname:<8} {record.name:<26} {record.getMessage()}"
        if prefix:
            base = f"{base} [{prefix}]"
        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_ATTRS and not key.startswith("_")
        }
        if extras:
            base = f"{base} {' '.join(f'{key}={value}' for key, value in extras.items())}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


class BoundLogger:
    """``logging.Logger`` with keyword context, e.g. ``log.info("x", n=1)``."""

    __slots__ = ("_logger", "_context")

    def __init__(self, logger: logging.Logger, context: dict[str, Any] | None = None) -> None:
        self._logger = logger
        self._context = context or {}

    def bind(self, **fields: Any) -> BoundLogger:
        return BoundLogger(self._logger, {**self._context, **_safe_extra(fields)})

    def _log(self, level: int, event: str, exc_info: bool = False, **fields: Any) -> None:
        extra = {**self._context, **_safe_extra(fields)}
        self._logger.log(level, event, extra=extra or None, exc_info=exc_info, stacklevel=3)

    def debug(self, event: str, **fields: Any) -> None:
        self._log(logging.DEBUG, event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self._log(logging.INFO, event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._log(logging.WARNING, event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self._log(logging.ERROR, event, **fields)

    def exception(self, event: str, **fields: Any) -> None:
        self._log(logging.ERROR, event, exc_info=True, **fields)

    def is_enabled_for(self, level: int) -> bool:
        return self._logger.isEnabledFor(level)

    @property
    def raw(self) -> logging.Logger:
        return self._logger


_configured = False


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    """Install the root handler. Safe to call repeatedly (worker + tests)."""
    global _configured
    numeric_level = getattr(logging, str(level).upper(), logging.INFO)
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else ConsoleFormatter())
    root.addHandler(handler)
    root.setLevel(numeric_level)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(numeric_level, logging.WARNING))
    _configured = True


def get_logger(name: str) -> BoundLogger:
    if not _configured:
        configure_logging(json_logs=False)
    return BoundLogger(logging.getLogger(name))


@contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Bind ``job_id`` / ``stage`` / ``turn`` etc. to all logs in the block."""
    merged = {
        **_CONTEXT.get(),
        **{key: value for key, value in fields.items() if value is not None},
    }
    token = _CONTEXT.set(merged)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def current_context() -> dict[str, Any]:
    return dict(_CONTEXT.get())
