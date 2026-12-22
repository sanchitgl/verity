"""Configuration: one TOML file, validated by Pydantic.

Reliability starts before any model is called. A config that names
an unknown key, an out-of-range threshold, a stage combination that
cannot work, or a model stage with no model fails at load time with
the offending path named, instead of failing halfway through a
batch or, worse, silently doing something else.

Every workflow stage is individually toggleable under ``[stages]``.
A disabled stage makes zero model calls and is recorded in the
audit as skipped by config, so turning a stage off is also turning
its cost off.

Secrets never live in the config file. A model names the
environment variable that holds its key through ``api_key_env``.
"""
from __future__ import annotations

import re
import tomllib
from enum import Enum
from pathlib import Path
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


class ConfigError(ValueError):
    """A config problem, with the offending path named in the message."""


class Stage(str, Enum):
    ORIENTATION = "orientation"
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    EVIDENCE_VERIFICATION = "evidence_verification"
    VALIDATION = "validation"
    CONFLICT_RESOLUTION = "conflict_resolution"


# Stages that call a model, and therefore need one configured.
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


class ModelConfig(StrictModel):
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
    # temperature below their default, so only an explicit value in
    # the config is sent. Set temperature = 0.0 for endpoints that
    # accept it and where deterministic output matters.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    structured_output: StructuredOutputMode = "json_schema"
    interface: Literal["auto", "chat", "decision"] = "auto"
    rules: list[FakeRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_provider(self) -> "ModelConfig":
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

    The factory receives a ModelConfig and returns an object with a
    ``complete`` method, a ``decide`` method, or both. Registration
    makes the name valid in config files loaded afterwards.
    """
    if not re.match(r"^[a-z][a-z0-9_]*$", name):
        raise ConfigError(f"provider name must be lowercase snake_case, got {name!r}")
    _CUSTOM_PROVIDERS[name] = factory


def custom_provider_factory(name: str) -> Any | None:
    return _CUSTOM_PROVIDERS.get(name)


class FieldConfig(StrictModel):
    """One extraction field for a document class.

    The user configures the field and what it means. The framework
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
    item_fields: list["FieldConfig"] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "FieldConfig":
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


class DocumentClass(StrictModel):
    """A document type the classifier can assign.

    ``description`` is written for the classifier prompt: what this
    document is, what it contains, and how it differs from the
    other classes. ``authority`` ranks this class in conflict
    resolution; a passport can outrank a worksheet by config,
    without any keyword matching.
    """

    name: Name
    description: str = ""
    authority: int = Field(default=1, ge=0)
    fields: list[FieldConfig] = Field(default_factory=list)
    rules: list[CrossFieldRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "DocumentClass":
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

    def field(self, name: str) -> FieldConfig | None:
        for item in self.fields:
            if item.name == name:
                return item
        return None


class StageConfig(StrictModel):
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


class EvidenceConfig(StrictModel):
    """Deterministic evidence verification settings."""

    require_verbatim: bool = True


class ThresholdConfig(StrictModel):
    """Selective prediction thresholds.

    Below a threshold the workflow abstains and routes to human
    review with the reason recorded, instead of guessing.
    """

    orientation_min_confidence: Confidence = 0.7
    classification_min_confidence: Confidence = 0.7
    field_min_confidence: Confidence = 0.6
    validation_min_confidence: Confidence = 0.7
    review_unknown_class: bool = True


class ResolverConfig(StrictModel):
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
    def _check_mode(self) -> "ResolverConfig":
        if self.mode != "deterministic":
            raise ValueError(
                f"resolver mode {self.mode!r} is reserved for a future "
                "model-assisted resolver and is not available yet; "
                "use 'deterministic'")
        return self


class WorkflowSection(StrictModel):
    name: str = "workflow"
    fixed_class: str = ""


class WorkflowConfig(StrictModel):
    """A complete document intelligence workflow.

    Build it from a TOML file with ``from_toml``, from a dict with
    ``model_validate``, or directly in Python. ``models`` maps each
    model stage to its ModelConfig; a stage with no entry inherits
    the ``default`` model when one is set. Only enabled stages need
    a model, so a disabled stage costs nothing and needs no key.
    """

    workflow: WorkflowSection = Field(default_factory=WorkflowSection)
    stages: StageConfig = Field(default_factory=StageConfig)
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    classes: list[DocumentClass] = Field(min_length=1)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    resolver: ResolverConfig = Field(default_factory=ResolverConfig)

    @property
    def name(self) -> str:
        return self.workflow.name

    @property
    def fixed_class(self) -> str:
        return self.workflow.fixed_class

    @field_validator("models")
    @classmethod
    def _check_model_keys(cls, models: dict[str, ModelConfig]) -> dict[str, ModelConfig]:
        allowed = {stage.value for stage in MODEL_STAGES} | {"default"}
        unknown = sorted(set(models) - allowed)
        if unknown:
            raise ValueError(
                f"models has unknown stage(s) {', '.join(unknown)}; "
                f"allowed stages are {', '.join(sorted(allowed))}")
        return models

    @model_validator(mode="after")
    def _check_workflow(self) -> "WorkflowConfig":
        names = [item.name for item in self.classes]
        if len(names) != len(set(names)):
            raise ValueError("duplicate document class names")
        stages = self.stages
        if self.fixed_class and self.document_class(self.fixed_class) is None:
            raise ValueError(
                f"workflow.fixed_class {self.fixed_class!r} is not a configured class")
        if stages.extraction and not stages.classification and not self.fixed_class:
            raise ValueError(
                "extraction needs classification enabled or workflow.fixed_class set, "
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

    def model_for(self, stage: Stage | str) -> ModelConfig:
        key = stage.value if isinstance(stage, Stage) else stage
        if key in self.models:
            return self.models[key]
        if "default" in self.models:
            return self.models["default"]
        raise ValueError(
            f"no model configured for stage {key!r}; set [models.{key}] "
            "or [models.default] in the config, or disable the stage")

    def document_class(self, name: str) -> DocumentClass | None:
        for item in self.classes:
            if item.name == name:
                return item
        return None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowConfig":
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(format_validation_error(exc)) from exc

    @classmethod
    def from_toml(cls, path: str | Path) -> "WorkflowConfig":
        file_path = Path(path)
        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"cannot read config file {file_path}: {exc}") from exc
        try:
            data = tomllib.loads(raw.decode("utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"invalid TOML in {file_path}: {exc}") from exc
        return cls.from_dict(data)


def format_validation_error(exc: ValidationError) -> str:
    """Field-level errors, one per line, with dotted paths."""
    lines = []
    for error in exc.errors():
        path = ".".join(str(part) for part in error["loc"]) or "config"
        lines.append(f"{path}: {error['msg']}")
    return "invalid config:\n" + "\n".join(lines)
