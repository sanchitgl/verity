"""Code-first Python API: contracts, document types, model shorthand.

This is the primary interface. A user defines extraction fields as
a Pydantic ``Contract`` class, binds it to a document type with a
description for the classifier, picks a model per stage with
``Model``, and toggles stages with ``Stages``. Everything converts
into the same validated ``WorkflowConfig`` the TOML path produces,
so both interfaces run the identical pipeline with the identical
reliability checks. Config files remain the deployment layer for
operations teams that change models or toggles without a deploy.

Evidence wrapping is automatic in both interfaces. The contract
declares values only; the framework requires a verbatim quote, a
page, and a confidence for every field at extraction time.
"""
from __future__ import annotations

import datetime
import re
import types
from dataclasses import dataclass, field as dataclass_field
from enum import Enum
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict

from .config import (
    ConfigError,
    CrossFieldRule,
    DocumentClass,
    EvidenceConfig,
    FieldConfig,
    ModelConfig,
    ResolverConfig,
    StageConfig,
    ThresholdConfig,
    WorkflowConfig,
)


class Contract(BaseModel):
    """Extraction fields for one document type, declared in code.

    Subclass it with typed fields::

        class MarriageCertificate(Contract):
            spouse_one: str
            spouse_two: str
            marriage_date: date
            officiant: str | None = None

    Supported field types are ``str``, ``int``, ``float``,
    ``bool``, ``date``, string-valued ``Enum`` subclasses, and
    ``list`` of any of those or of another ``Contract``. A field
    typed ``Optional[...]`` or ``... | None`` with a ``None``
    default is optional; every other field is required.
    ``Field(description=...)`` and ``Field(pattern=...)`` metadata
    carry into the extraction prompt and schema. Other Pydantic
    constraints are rejected loudly instead of being silently
    dropped, because a constraint the pipeline does not enforce
    would be a false reliability claim.
    """

    model_config = ConfigDict(extra="forbid")


class Stages(StageConfig):
    """Which workflow stages run. Every stage is a toggle.

    ``Stages(orientation=False)`` is the common case. A disabled
    stage makes zero model calls and needs no model.
    """


def Model(name: str | None = None, **overrides: Any) -> ModelConfig:
    """Pick a stage model by shorthand, with explicit overrides.

    Shorthands:

    - ``ollama/<model>``: a local Ollama server through its
      OpenAI-compatible endpoint, no key, temperature 0.
    - ``gpt...`` and ``o1``/``o3``/``o4`` style names: OpenAI,
      key from ``OPENAI_API_KEY``, temperature 0.
    - ``claude...``: Anthropic through its OpenAI-compatible
      endpoint, key from ``ANTHROPIC_API_KEY``, and no temperature
      sent, because newer Claude models reject one below their
      default through that endpoint.
    - ``fake``: the scripted offline provider. Pass ``rules`` as a
      list of dicts or ``FakeRule`` objects.

    Any ``ModelConfig`` field can be overridden by keyword:
    ``base_url``, ``api_key_env``, ``temperature``, ``provider``,
    ``structured_output``, ``timeout_seconds``, ``endpoint_url``,
    ``interface``, ``rules``. With no name at all, the keywords
    alone define the model, which is how decision endpoints and
    custom providers are configured in code. An unknown shorthand
    raises instead of guessing an endpoint; pass ``base_url`` and
    ``api_key_env`` explicitly for any other OpenAI-compatible
    server, or pass ``base_url`` alongside any model name.
    """
    values: dict[str, Any] = {}
    if name is not None:
        try:
            values.update(_model_shorthand(name))
        except ConfigError:
            if "base_url" not in overrides and "provider" not in overrides:
                raise
            # An explicit endpoint makes any model name usable.
            values.update({"provider": "openai_compatible",
                           "model": name})
    values.update(overrides)
    if not values:
        raise ConfigError(
            "Model() needs a model name shorthand or explicit keywords "
            "such as provider and endpoint_url")
    try:
        return ModelConfig(**values)
    except Exception as exc:
        raise ConfigError(f"invalid Model(...): {exc}") from exc


def _model_shorthand(name: str) -> dict[str, Any]:
    if name == "fake":
        return {"provider": "fake", "model": "fake"}
    if name.startswith("ollama/"):
        model = name[len("ollama/"):]
        if not model:
            raise ConfigError("ollama shorthand needs a model, "
                              "for example Model('ollama/llama3.2:1b')")
        return {"provider": "openai_compatible", "model": model,
                "base_url": "http://localhost:11434/v1",
                "api_key_env": "", "temperature": 0.0,
                "timeout_seconds": 300.0,
                "structured_output": "json_schema"}
    if name.startswith("gpt") or re.match(r"^o\d", name):
        return {"provider": "openai_compatible", "model": name,
                "base_url": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY", "temperature": 0.0,
                "timeout_seconds": 120.0,
                "structured_output": "json_schema"}
    if name.startswith("claude"):
        return {"provider": "openai_compatible", "model": name,
                "base_url": "https://api.anthropic.com/v1",
                "api_key_env": "ANTHROPIC_API_KEY",
                "timeout_seconds": 120.0,
                "structured_output": "json_schema"}
    raise ConfigError(
        f"unknown model shorthand {name!r}; use 'ollama/<model>', a "
        "gpt or o-series name, a claude name, 'fake', or pass "
        "base_url and api_key_env explicitly")


@dataclass(frozen=True)
class DocumentType:
    """One document class: name, classifier description, contract.

    ``authority`` ranks this type in cross-document conflict
    resolution. ``rules`` are deterministic cross-field rules.
    A type with no contract extracts nothing, which fits an
    ``other`` catch-all class.
    """

    name: str
    description: str = ""
    contract: type[Contract] | None = None
    authority: int = 1
    rules: list[CrossFieldRule] = dataclass_field(default_factory=list)

    def to_document_class(self) -> DocumentClass:
        fields = contract_fields(self.contract) if self.contract else []
        return DocumentClass(name=self.name, description=self.description,
                             authority=self.authority, fields=fields,
                             rules=list(self.rules))


# Alias matching the config-side vocabulary. DocumentType is the
# primary name because DocumentClass is the validated config model.
DocumentClassSpec = DocumentType


_SCALAR_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    datetime.date: "date",
}


def contract_fields(contract: type[Contract]) -> list[FieldConfig]:
    """Convert a Contract class into validated field configs."""
    if not (isinstance(contract, type) and issubclass(contract, Contract)):
        raise ConfigError(
            f"contract must be a Contract subclass, got {contract!r}")
    return [_field_config(name, info)
            for name, info in contract.model_fields.items()]


def _field_config(name: str, info: Any) -> FieldConfig:
    annotation, optional, pattern = _unwrap(info.annotation)
    required = not optional and info.is_required()
    description = info.description or ""
    for constraint in info.metadata:
        found = getattr(constraint, "pattern", None)
        if found:
            pattern = found
        else:
            raise ConfigError(
                f"contract field {name!r}: constraint {constraint!r} is "
                "not carried into the pipeline yet; only description "
                "and pattern metadata are supported")
    values = _type_values(name, annotation)
    return FieldConfig(name=name, description=description,
                       required=required, pattern=pattern or "", **values)


def _unwrap(annotation: Any) -> tuple[Any, bool, str]:
    """Strip Annotated and Optional wrappers, collecting pattern."""
    pattern = ""
    optional = False
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            args = get_args(annotation)
            annotation = args[0]
            for meta in args[1:]:
                found = getattr(meta, "pattern", None)
                if found:
                    pattern = found
            continue
        if origin is Union or origin is types.UnionType:
            args = [arg for arg in get_args(annotation)
                    if arg is not type(None)]
            if len(args) != len(get_args(annotation)):
                optional = True
            if len(args) != 1:
                raise ConfigError(
                    f"unsupported union annotation {annotation!r}; "
                    "use a single type or Optional[type]")
            annotation = args[0]
            continue
        return annotation, optional, pattern


def _type_values(name: str, annotation: Any) -> dict[str, Any]:
    """FieldConfig type keys for one contract annotation."""
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        if len(args) != 1:
            raise ConfigError(
                f"contract field {name!r}: list fields need an item "
                "type, for example list[str]")
        item, item_optional, _pattern = _unwrap(args[0])
        if item_optional:
            raise ConfigError(
                f"contract field {name!r}: list items cannot be Optional")
        if isinstance(item, type) and issubclass(item, Contract):
            return {"type": "list",
                    "item_fields": contract_fields(item)}
        item_values = _scalar_values(name, item)
        return {"type": "list", "item_type": item_values["type"],
                "values": item_values.get("values", [])}
    return _scalar_values(name, annotation)


def _scalar_values(name: str, annotation: Any) -> dict[str, Any]:
    if annotation in _SCALAR_TYPES:
        return {"type": _SCALAR_TYPES[annotation]}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        values = [member.value for member in annotation]
        if not values or not all(isinstance(value, str) for value in values):
            raise ConfigError(
                f"contract field {name!r}: enum values must be strings")
        return {"type": "enum", "values": values}
    raise ConfigError(
        f"contract field {name!r}: unsupported type {annotation!r}; "
        "use str, int, float, bool, date, a string Enum, or a list "
        "of those or of a nested Contract")


def _as_model(value: Any) -> ModelConfig:
    if isinstance(value, ModelConfig):
        return value
    if isinstance(value, str):
        return Model(value)
    if isinstance(value, dict):
        return Model(**value)
    raise ConfigError(
        f"stage model must be Model(...), a shorthand string, a dict, "
        f"or ModelConfig, got {value!r}")


def _as_document_class(value: Any) -> DocumentClass:
    if isinstance(value, DocumentClass):
        return value
    if isinstance(value, DocumentType):
        return value.to_document_class()
    if isinstance(value, dict):
        return DocumentClass.model_validate(value)
    raise ConfigError(
        f"classes entries must be DocumentType, DocumentClass, or a "
        f"dict, got {value!r}")


def build_workflow_config(
    *,
    name: str = "workflow",
    classes: list[Any] | None = None,
    classification: Any = None,
    extraction: Any = None,
    validation: Any = None,
    orientation: Any = None,
    default_model: Any = None,
    stages: Any = None,
    thresholds: Any = None,
    evidence: Any = None,
    resolver_config: Any = None,
    fixed_class: str = "",
) -> WorkflowConfig:
    """Assemble the same WorkflowConfig the TOML path validates."""
    if not classes:
        raise ConfigError(
            "Workflow(...) in code needs classes=[DocumentType(...), ...]")
    models: dict[str, ModelConfig] = {}
    for stage_name, value in (("orientation", orientation),
                              ("classification", classification),
                              ("extraction", extraction),
                              ("validation", validation),
                              ("default", default_model)):
        if value is not None:
            models[stage_name] = _as_model(value)
    data: dict[str, Any] = {
        "workflow": {"name": name, "fixed_class": fixed_class},
        "classes": [_as_document_class(item).model_dump(mode="json")
                    for item in classes],
        "models": {key: value.model_dump(mode="json")
                   for key, value in models.items()},
    }
    if stages is not None:
        data["stages"] = (stages.model_dump(mode="json")
                          if isinstance(stages, StageConfig) else stages)
    if thresholds is not None:
        data["thresholds"] = (
            thresholds.model_dump(mode="json")
            if isinstance(thresholds, ThresholdConfig) else thresholds)
    if evidence is not None:
        data["evidence"] = (evidence.model_dump(mode="json")
                            if isinstance(evidence, EvidenceConfig)
                            else evidence)
    if resolver_config is not None:
        data["resolver"] = (
            resolver_config.model_dump(mode="json")
            if isinstance(resolver_config, ResolverConfig)
            else resolver_config)
    return WorkflowConfig.from_dict(data)
