"""Internal validated workflow specification.

The Python API is the only public configuration surface. Contracts,
document types, stage models, and stage toggles declared in code
convert into these private spec models, which Pydantic validates
before any model is called: an out-of-range threshold, a stage
combination that cannot work, or an enabled stage with no model
fails at construction with the offending path named, instead of
failing halfway through a batch.

Every workflow stage is individually toggleable through ``Stages``.
A disabled stage makes zero model calls and is recorded in the
audit as skipped, so turning a stage off is also turning its cost
off. Secrets never live in code or spec objects. A model names the
environment variable that holds its key through ``api_key_env``.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class WorkflowError(ValueError):
    """A workflow setup problem, with the offending path named."""


class Stage(str, Enum):
    ORIENTATION = "orientation"
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    EVIDENCE_VERIFICATION = "evidence_verification"
    VALIDATION = "validation"
    CONFLICT_RESOLUTION = "conflict_resolution"


# Stages that call a model, and therefore need one declared.
MODEL_STAGES = (Stage.ORIENTATION, Stage.CLASSIFICATION,
                Stage.EXTRACTION, Stage.VALIDATION)

ProviderName = Literal["fake", "openai_compatible", "decision_http"]
FieldType = Literal["string", "number", "integer", "boolean", "date", "enum",
                    "list"]
ScalarFieldType = Literal["string", "number", "integer", "boolean", "date",
                          "enum"]
StructuredOutputMode = Literal["json_schema", "json_object", "prompt_only"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True,
                              str_strip_whitespace=True)


class FakeRule(StrictModel):
    """One scripted response for the offline fake provider.

    The rule fires when every string in ``matches`` appears in the
    prompt or decision payload. ``response`` is returned as JSON
    when it is a mapping, or verbatim when it is a string, which
    makes it possible to script malformed output for repair tests.
    """

    matches: list[str] = Field(min_length=1)
    response: Any

    @model_validator(mode="before")
    @classmethod
    def _accept_match_singular(cls, data: Any) -> Any:
        if isinstance(data, dict) and "matches" not in data and "match" in data:
            data = {**data, "matches": [data["match"]]}
            data.pop("match")
        return data


class _ModelSpec(StrictModel):
    """How one pipeline stage reaches its model.

    ``openai_compatible`` covers OpenAI and any server speaking the
    same chat completions API, including local servers, through
    ``base_url``. ``decision_http`` posts JSON to a decision
    endpoint, for example a TypeScript service or a decision API,
    and expects a label and confidence back. ``fake`` runs scripted
    responses offline. Custom providers registered in code with
    ``register_provider`` are also valid names here.
    """

    provider: str = "fake"
    model: str = ""
    base_url: str = "https://api.openai.com/v1"
    endpoint_url: str = ""
    api_key_env: str = ""
    # Omitted by default, not sent as 0.0. Some endpoints reject a
    # temperature below their default, so only an explicit value is
    # sent. Pass temperature=0.0 to Model(...) for endpoints that
    # accept it and where deterministic output matters.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    structured_output: StructuredOutputMode = "json_schema"
    interface: Literal["auto", "chat", "decision"] = "auto"
    rules: list[FakeRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_provider(self) -> "_ModelSpec":
        known = ("fake", "openai_compatible", "decision_http")
        if self.provider not in known and self.provider not in _CUSTOM_PROVIDERS:
            raise ValueError(
                f"provider {self.provider!r} is not one of {', '.join(known)} "
                "and no custom provider is registered under that name")
        if self.provider == "openai_compatible" and not self.model:
            raise ValueError("openai_compatible provider requires a model name")
        if self.provider == "decision_http" and not self.endpoint_url:
            raise ValueError("decision_http provider requires endpoint_url")
        return self


_CUSTOM_PROVIDERS: dict[str, Any] = {}


def register_provider(name: str, factory: Any) -> None:
    """Register a custom model provider factory under ``name``.

    The factory receives the stage model spec and returns an object
    with a ``complete`` method, a ``decide`` method, or both.
    Registration makes the name valid in ``Model(provider=name)``.
    """
    if not re.match(r"^[a-z][a-z0-9_]*$", name):
        raise WorkflowError(f"provider name must be lowercase snake_case, got {name!r}")
    _CUSTOM_PROVIDERS[name] = factory


def custom_provider_factory(name: str) -> Any | None:
    return _CUSTOM_PROVIDERS.get(name)


class _FieldSpec(StrictModel):
    """One extraction field for a document class.

    The contract declares the field and what it means. The framework
    adds the evidence requirement automatically: every extracted
    value must arrive with a verbatim quote, a page, and a
    confidence, and the quote is checked against the page text.
    """

    name: Name
    type: FieldType = "string"
    description: str = ""
    required: bool = True
    pattern: str = ""
    values: list[str] = Field(default_factory=list)
    # List fields: item_type for a list of scalars or enum values,
    # item_fields for a list of nested objects. Exactly one of the
    # two, and only when type is "list". The evidence quote covers
    # the whole list; per-item evidence is not claimed.
    item_type: ScalarFieldType | None = None
    item_fields: list["_FieldSpec"] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "_FieldSpec":
        if self.type == "list":
            if bool(self.item_type) == bool(self.item_fields):
                raise ValueError(
                    f"field {self.name!r}: type 'list' requires exactly "
                    "one of item_type or item_fields")
            if self.item_type == "enum" and not self.values:
                raise ValueError(
                    f"field {self.name!r}: list of enum requires values")
        else:
            if self.item_type or self.item_fields:
                raise ValueError(
                    f"field {self.name!r}: item_type and item_fields "
                    "only apply to list fields")
            if self.type == "enum" and not self.values:
                raise ValueError(
                    f"field {self.name!r}: type 'enum' requires values")
        if self.pattern:
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(
                    f"field {self.name!r}: invalid pattern: {exc}") from exc
            stringy = self.type in ("string", "enum") or (
                self.type == "list" and self.item_type in ("string", "enum"))
            if not stringy:
                raise ValueError(
                    f"field {self.name!r}: pattern only applies to string fields")
        return self


class CrossFieldRule(StrictModel):
    """A deterministic rule spanning two fields of one class.

    ``date_before`` requires the first date field to be strictly
    before the second when both are present, for example a birth
    date before an expiry date. Rules are checked without a model.
    """

    kind: Literal["date_before"] = "date_before"
    field: Name
    other: Name
    description: str = ""


class _DocumentSpec(StrictModel):
    """A document type the classifier can assign.

    ``description`` is written for the classifier prompt: what this
    document is, what it contains, and how it differs from the
    other classes. ``authority`` ranks this class in conflict
    resolution; a passport can outrank a worksheet by declaration,
    without any keyword matching.
    """

    name: Name
    description: str = ""
    authority: int = Field(default=1, ge=0)
    fields: list[_FieldSpec] = Field(default_factory=list)
    rules: list[CrossFieldRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "_DocumentSpec":
        names = [item.name for item in self.fields]
        if len(names) != len(set(names)):
            raise ValueError(f"class {self.name!r}: duplicate field names")
        known = set(names)
        for rule in self.rules:
            for ref in (rule.field, rule.other):
                if ref not in known:
                    raise ValueError(
                        f"class {self.name!r}: rule references unknown field {ref!r}")
        return self

    def field(self, name: str) -> _FieldSpec | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None


class _StageSpec(StrictModel):
    """Which workflow stages run. Every stage is a toggle.

    Defaults run the full reliability pipeline except orientation,
    which is opt-in because it only matters for scanned pages. A
    disabled stage makes zero model calls.
    """

    orientation: bool = False
    classification: bool = True
    extraction: bool = True
    evidence_verification: bool = True
    validation: bool = True
    conflict_resolution: bool = True

    def enabled(self, stage: Stage) -> bool:
        return bool(getattr(self, stage.value))

    def enabled_stages(self) -> list[Stage]:
        return [stage for stage in Stage if self.enabled(stage)]

    def disabled_stages(self) -> list[Stage]:
        return [stage for stage in Stage if not self.enabled(stage)]


class EvidenceOptions(StrictModel):
    """Deterministic evidence verification settings."""

    require_verbatim: bool = True


class Thresholds(StrictModel):
    """Selective prediction thresholds.

    Below a threshold the workflow abstains and routes to human
    review with the reason recorded, instead of guessing.
    """

    orientation_min_confidence: Confidence = 0.7
    classification_min_confidence: Confidence = 0.7
    field_min_confidence: Confidence = 0.6
    validation_min_confidence: Confidence = 0.7
    review_unknown_class: bool = True


class ResolverOptions(StrictModel):
    """Cross-document conflict resolution settings.

    ``deterministic`` is the shipped resolver: highest class
    authority wins, equal-authority disagreement escalates,
    corroboration is noted. ``reasoning`` and ``hybrid`` are
    reserved names for a model-assisted resolver; loading one
    fails until that resolver exists, rather than silently running
    something else.
    """

    mode: Literal["deterministic", "reasoning", "hybrid"] = "deterministic"
    authority_policy: Literal["class", "manual"] = "class"

    @model_validator(mode="after")
    def _check_mode(self) -> "ResolverOptions":
        if self.mode != "deterministic":
            raise ValueError(
                f"resolver mode {self.mode!r} is reserved for a future "
                "model-assisted resolver and is not available yet; "
                "use 'deterministic'")
        return self


class _WorkflowSection(StrictModel):
    name: str = "workflow"
    fixed_class: str = ""


class _WorkflowSpec(StrictModel):
    """A complete workflow, assembled by the Python API.

    Internal only. ``models`` maps each model stage to its spec; a
    stage with no entry inherits the ``default`` model when one is
    set. Only enabled stages need a model, so a disabled stage
    costs nothing and needs no key.
    """

    workflow: _WorkflowSection = Field(default_factory=_WorkflowSection)
    stages: _StageSpec = Field(default_factory=_StageSpec)
    models: dict[str, _ModelSpec] = Field(default_factory=dict)
    classes: list[_DocumentSpec] = Field(min_length=1)
    evidence: EvidenceOptions = Field(default_factory=EvidenceOptions)
    thresholds: Thresholds = Field(default_factory=Thresholds)
    resolver: ResolverOptions = Field(default_factory=ResolverOptions)

    @property
    def name(self) -> str:
        return self.workflow.name

    @property
    def fixed_class(self) -> str:
        return self.workflow.fixed_class

    @field_validator("models")
    @classmethod
    def _check_model_keys(cls, models: dict[str, _ModelSpec]) -> dict[str, _ModelSpec]:
        allowed = {stage.value for stage in MODEL_STAGES} | {"default"}
        unknown = sorted(set(models) - allowed)
        if unknown:
            raise ValueError(
                f"models has unknown stage(s) {', '.join(unknown)}; "
                f"allowed stages are {', '.join(sorted(allowed))}")
        return models

    @model_validator(mode="after")
    def _check_workflow(self) -> "_WorkflowSpec":
        names = [item.name for item in self.classes]
        if len(names) != len(set(names)):
            raise ValueError("duplicate document class names")
        stages = self.stages
        if self.fixed_class and self.document_spec(self.fixed_class) is None:
            raise ValueError(
                f"fixed_class {self.fixed_class!r} is not a declared document type")
        if stages.extraction and not stages.classification and not self.fixed_class:
            raise ValueError(
                "Step 4: extraction needs classification enabled or a "
                "fixed class set with workflow.set_fixed_class(...), "
                "so the workflow knows which fields to extract")
        for stage, need in ((Stage.EVIDENCE_VERIFICATION, "evidence verification"),
                            (Stage.VALIDATION, "validation"),
                            (Stage.CONFLICT_RESOLUTION, "conflict resolution")):
            if stages.enabled(stage) and not stages.extraction:
                raise ValueError(f"{need} needs extraction enabled")
        for stage in MODEL_STAGES:
            if stages.enabled(stage):
                model = self.model_for(stage)  # raises when unset
                if stage is Stage.EXTRACTION and (
                        model.provider == "decision_http"
                        or model.interface == "decision"):
                    raise ValueError(
                        "the extraction stage needs a chat provider; "
                        "decision services cannot extract fields and evidence")
        return self

    def model_for(self, stage: Stage | str) -> _ModelSpec:
        key = stage.value if isinstance(stage, Stage) else stage
        if key in self.models:
            return self.models[key]
        if "default" in self.models:
            return self.models["default"]
        raise ValueError(
            f"Step 1 incomplete: no model set for {key}. Call "
            f"workflow.set_model({key!r}, Model(...)), set a default "
            "with workflow.set_default_model(Model(...)), or disable "
            f"the stage with workflow.set_stages({key}=False).")

    def document_spec(self, name: str) -> _DocumentSpec | None:
        for item in self.classes:
            if item.name == name:
                return item
        return None


def format_validation_error(exc: ValidationError) -> str:
    """Field-level errors, one per line, with dotted paths."""
    lines = []
    for error in exc.errors():
        path = ".".join(str(part) for part in error["loc"]) or "workflow"
        lines.append(f"{path}: {error['msg']}")
    return "invalid workflow setup:\n" + "\n".join(lines)
