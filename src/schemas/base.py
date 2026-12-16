"""Base class for every Pydantic data contract shared between stages."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    """Strict, immutable-by-convention contract.

    ``extra="forbid"`` is what keeps stages honest: a producer cannot smuggle a
    field past a consumer, and a typo in a stage fails loudly at the boundary
    instead of silently producing ``None`` downstream.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        populate_by_name=True,
    )
