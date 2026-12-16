"""Atomic JSON helpers shared by stages, the API and the evaluator."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel


def write_json(path: str | Path, payload: BaseModel | dict[str, Any] | list[Any]) -> Path:
    """Write JSON atomically: a crashed write never leaves a half artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, BaseModel):
        data = payload.model_dump(mode="json")
    else:
        data = payload
    handle, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return path


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


SchemaT = TypeVar("SchemaT", bound=BaseModel)


def load_contract(path: str | Path, schema: type[SchemaT]) -> SchemaT:
    """Validate an artifact against its contract, failing loudly on drift."""
    return schema.model_validate(read_json(path))
