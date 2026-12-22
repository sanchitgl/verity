"""Result models. Every stage output is a Pydantic model.

Nothing crosses a stage boundary as a loose dict. Classification,
orientation, extraction, validation, resolution, and the final
workflow result all have a schema, so a malformed value fails at
the boundary where it was produced, with the field named, instead
of surfacing later as a wrong answer. Everything serializes with
``model_dump(mode="json")``.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = float  # constrained at construction sites with Field(ge=0, le=1)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrientationDecision(_Model):
    """Per-page orientation finding and the correction to apply.

    ``detected_rotation`` is how far clockwise the page appears
    rotated from upright. ``correction`` is the clockwise rotation
    to apply to make it upright, so the two sum to a full turn.
    """

    page: int = Field(ge=1)
    detected_rotation: Literal[0, 90, 180, 270]
    correction: Literal[0, 90, 180, 270]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class ClassificationResult(_Model):
    document_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    source: Literal["model", "decision", "fixed", "skipped"] = "model"


class EvidenceSpan(_Model):
    quote: str = ""
    page: int | None = None
    verbatim: bool | None = None  # None when verification did not run


class ValidationVerdict(_Model):
    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class FieldResult(_Model):
    name: str
    value: Any = None
    evidence: EvidenceSpan = Field(default_factory=EvidenceSpan)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: Literal["accepted", "rejected", "missing"] = "missing"
    validation: ValidationVerdict | None = None
    problems: list[str] = Field(default_factory=list)


class AuditEntry(_Model):
    """One stage event: a model call, a deterministic check, or a skip."""

    stage: str
    doc_id: str
    provider: str = ""
    model: str = ""
    prompt_version: str = ""
    input_hash: str = ""
    output_summary: str = ""
    latency_ms: float = 0.0
    attempt: int = 1
    decision: str = ""


class DocumentResult(_Model):
    doc_id: str
    document_class: str = "unknown"
    classification: ClassificationResult | None = None
    orientation: list[OrientationDecision] = Field(default_factory=list)
    fields: dict[str, FieldResult] = Field(default_factory=dict)
    status: Literal["finalize", "human_review"] = "human_review"
    reasons: list[str] = Field(default_factory=list)


class FieldCandidate(_Model):
    """One accepted extraction entering conflict resolution."""

    field: str
    value: Any
    doc_id: str
    document_class: str
    authority: int = Field(ge=0)
    quote: str = ""
    page: int | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ResolvedField(_Model):
    field: str
    value: Any = None
    status: Literal["resolved", "conflict"] = "resolved"
    authority: int = 0
    sources: list[str] = Field(default_factory=list)
    corroborations: int = 0
    superseded: list[FieldCandidate] = Field(default_factory=list)
    contenders: list[FieldCandidate] = Field(default_factory=list)


class WorkflowResult(_Model):
    workflow: str
    status: Literal["finalize", "human_review"]
    reasons: list[str] = Field(default_factory=list)
    documents: list[DocumentResult] = Field(default_factory=list)
    resolved_fields: dict[str, ResolvedField] = Field(default_factory=dict)
    conflicts: list[str] = Field(default_factory=list)
    stages_enabled: list[str] = Field(default_factory=list)
    stages_skipped: list[str] = Field(default_factory=list)
    model_calls: dict[str, int] = Field(default_factory=dict)
    audit: list[AuditEntry] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
