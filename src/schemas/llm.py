"""Contracts for the Stage 7 LLM round trips (structured output shapes)."""

from __future__ import annotations

from pydantic import Field

from src.schemas.base import ContractModel


class RomanisedTurn(ContractModel):
    turn_id: str
    text_roman: str
    # Terms the model corrected, kept for auditability of the repair pass.
    repaired_terms: list[str] = Field(default_factory=list)


class RomanisedBlock(ContractModel):
    turns: list[RomanisedTurn] = Field(default_factory=list)


class DialogueDigest(ContractModel):
    """Map-phase summary of a long dialogue chunk."""

    summary: str
    decisions: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class DigestBlock(ContractModel):
    digests: list[DialogueDigest] = Field(default_factory=list)
