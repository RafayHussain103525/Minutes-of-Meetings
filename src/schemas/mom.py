"""Stage 7 contracts: Minutes of Meeting."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from src.schemas.base import ContractModel


class ActionItem(ContractModel):
    task: str
    owner: str | None = None
    deadline: str | None = None
    context: str | None = None
    provenance: Literal["stated", "inferred"] = "stated"
    # Dialogue turn ids (T0004) that state this item. An item that cites no
    # turn cannot be checked against the transcript, so the schema asks for
    # the citation and the caller verifies it.
    turn_ids: list[str] = Field(default_factory=list)


class Decision(ContractModel):
    decision: str
    rationale: str | None = None
    decided_by: list[str] = Field(default_factory=list)
    turn_ids: list[str] = Field(default_factory=list)


class KeyFigure(ContractModel):
    """Amounts, costs and quantities that must never be paraphrased."""

    label: str
    value: str
    currency: str | None = None
    context: str | None = None


class MinutesOfMeeting(ContractModel):
    title: str
    meeting_date: str | None = None
    participants: list[str] = Field(default_factory=list)
    executive_summary: str
    agenda: list[str] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    key_figures: list[KeyFigure] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    language_notes: str | None = None
    generated_by: str | None = None
