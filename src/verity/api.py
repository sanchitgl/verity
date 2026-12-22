"""Code-first Python API: contracts, document types, model shorthand.

Configuration is step by step on the ``Workflow`` builder: set a
model for each stage, add document classes for classification,
add extraction fields to each class, set stage toggles and
options, then validate and run. Each section is configured and
inspected separately, and setup errors name the missing step.

Evidence wrapping is automatic. Contracts and inline fields
declare values only; the framework requires a verbatim quote, a
page, and a confidence for every field at extraction time.
"""
from __future__ import annotations

import datetime
import re
import types
from dataclasses import dataclass, field as dataclass_field
from types import SimpleNamespace
from enum import Enum
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from ._spec import (
    WorkflowError,
    CrossFieldRule,
    _DocumentSpec,
    EvidenceOptions,
    _FieldSpec,
    _ModelSpec,
    _StageSpec,
    Thresholds,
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


class Stages(_StageSpec):
    """Which workflow stages run. Every stage is a toggle.

    Prefer ``workflow.set_stages(orientation=False)`` in builder
    code. A disabled stage makes zero model calls and needs no
    model.
    """


def Model(name: str | None = None, **overrides: Any) -> _ModelSpec:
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
    - ``jev...``: the TypeSafe Jev decision model, for example
      ``jev-1.16.0``. Key from ``TYPESAFE_API_KEY``. Decision
      stages only: classification, validation, orientation.
      Extraction needs a chat model.
    - ``fake``: the scripted offline provider. Pass ``rules`` as a
      list of dicts or ``FakeRule`` objects.

    Any model setting can be overridden by keyword:
    ``base_url``, ``api_key_env``, ``temperature``, ``provider``,
    ``structured_output``, ``timeout_seconds``, ``endpoint_url``,
    ``interface``, ``rules``. With no name at all, the keywords
    alone define the model, which is how decision endpoints and
    custom providers are declared in code. An unknown shorthand
    raises instead of guessing an endpoint; pass ``base_url`` and
    ``api_key_env`` explicitly for any other OpenAI-compatible
    server, or pass ``base_url`` alongside any model name.
    """
    values: dict[str, Any] = {}
    if name is not None:
        try:
            values.update(_model_shorthand(name))
        except WorkflowError:
            if "base_url" not in overrides and "provider" not in overrides:
                raise
            # An explicit endpoint makes any model name usable.
            values.update({"provider": "openai_compatible",
                           "model": name})
    values.update(overrides)
    if not values:
        raise WorkflowError(
            "Model() needs a model name shorthand or explicit keywords "
            "such as provider and endpoint_url")
    try:
        return _ModelSpec(**values)
    except Exception as exc:
        raise WorkflowError(f"invalid Model(...): {exc}") from exc


def _model_shorthand(name: str) -> dict[str, Any]:
    if name == "fake":
        return {"provider": "fake", "model": "fake"}
    if name.startswith("ollama/"):
        model = name[len("ollama/"):]
        if not model:
            raise WorkflowError("ollama shorthand needs a model, "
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
    if name.startswith("jev"):
        return {"provider": "jev", "model": name,
                "base_url": "https://api.typesafe.ai/v1",
                "api_key_env": "TYPESAFE_API_KEY",
                "interface": "decision",
                "timeout_seconds": 60.0}
    if name.startswith("claude"):
        return {"provider": "openai_compatible", "model": name,
                "base_url": "https://api.anthropic.com/v1",
                "api_key_env": "ANTHROPIC_API_KEY",
                "timeout_seconds": 120.0,
                "structured_output": "json_schema"}
    raise WorkflowError(
        f"unknown model shorthand {name!r}; use 'ollama/<model>', a "
        "gpt or o-series name, a claude name, a jev name, 'fake', or pass "
        "base_url and api_key_env explicitly")


@dataclass(frozen=True)
class DocumentType:
    """One document class: name, classifier description, contract.

    ``rules`` are deterministic cross-field rules. A type with no
    contract extracts nothing, which fits an ``other`` catch-all
    class.
    """

    name: str
    description: str = ""
    contract: type[Contract] | None = None
    rules: list[CrossFieldRule] = dataclass_field(default_factory=list)

    def to_document_spec(self) -> _DocumentSpec:
        fields = contract_fields(self.contract) if self.contract else []
        return _DocumentSpec(name=self.name, description=self.description,
                             fields=fields, rules=list(self.rules))



_SCALAR_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    datetime.date: "date",
}


def contract_fields(contract: type[Contract]) -> list[_FieldSpec]:
    """Convert a Contract class into validated field specs."""
    if not (isinstance(contract, type) and issubclass(contract, Contract)):
        raise WorkflowError(
            f"contract must be a Contract subclass, got {contract!r}")
    return [_field_spec(name, info)
            for name, info in contract.model_fields.items()]


def _field_spec(name: str, info: Any) -> _FieldSpec:
    annotation, optional, pattern = _unwrap(info.annotation)
    required = not optional and info.is_required()
    description = info.description or ""
    for constraint in info.metadata:
        found = getattr(constraint, "pattern", None)
        if found:
            pattern = found
        else:
            raise WorkflowError(
                f"contract field {name!r}: constraint {constraint!r} is "
                "not carried into the pipeline yet; only description "
                "and pattern metadata are supported")
    values = _type_values(name, annotation)
    return _FieldSpec(name=name, description=description,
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
                raise WorkflowError(
                    f"unsupported union annotation {annotation!r}; "
                    "use a single type or Optional[type]")
            annotation = args[0]
            continue
        return annotation, optional, pattern


def _type_values(name: str, annotation: Any) -> dict[str, Any]:
    """Field spec type keys for one contract annotation."""
    origin = get_origin(annotation)
    if origin is list:
        args = get_args(annotation)
        if len(args) != 1:
            raise WorkflowError(
                f"contract field {name!r}: list fields need an item "
                "type, for example list[str]")
        item, item_optional, _pattern = _unwrap(args[0])
        if item_optional:
            raise WorkflowError(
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
            raise WorkflowError(
                f"contract field {name!r}: enum values must be strings")
        return {"type": "enum", "values": values}
    raise WorkflowError(
        f"contract field {name!r}: unsupported type {annotation!r}; "
        "use str, int, float, bool, date, a string Enum, or a list "
        "of those or of a nested Contract")


def _as_model(value: Any) -> _ModelSpec:
    if isinstance(value, _ModelSpec):
        return value
    if isinstance(value, str):
        return Model(value)
    raise WorkflowError(
        f"stage model must be Model(...) or a shorthand string, "
        f"got {value!r}")


@dataclass(frozen=True)
class FieldSetup:
    """Readable snapshot of one extraction field in a workflow."""

    name: str
    type: str
    required: bool = True
    description: str = ""

    def __repr__(self) -> str:
        need = "required" if self.required else "optional"
        return f"FieldSetup({self.name!r}, {self.type!r}, {need})"


@dataclass(frozen=True)
class DocumentClassSetup:
    """Readable snapshot of one document class in a workflow."""

    name: str
    description: str = ""
    fields: tuple[FieldSetup, ...] = ()
    rules: tuple[CrossFieldRule, ...] = ()

    @property
    def field_names(self) -> list[str]:
        return [item.name for item in self.fields]

    def __repr__(self) -> str:
        return (f"DocumentClassSetup({self.name!r}, "
                f"fields={self.field_names!r})")


def field_setup(spec: _FieldSpec) -> FieldSetup:
    return FieldSetup(name=spec.name, type=spec.type,
                      required=spec.required,
                      description=spec.description)


def inline_field_specs(definitions: dict[str, Any]) -> list[_FieldSpec]:
    """Convert inline field definitions into validated field specs.

    Each value is a type, for example ``str``, ``int``,
    ``Optional[str]``, or ``list[str]``. Metadata goes in a tuple
    with Pydantic ``Field``, for example
    ``(str, Field(description="Full name."))`` or
    ``(str, Field(pattern=r"^TF-\\d+$"))``. A ``Field`` default of
    ``None`` makes the field optional, as does ``Optional[...]``.
    """
    return [_inline_field_spec(name, value)
            for name, value in definitions.items()]


def _inline_field_spec(name: str, value: Any) -> _FieldSpec:
    annotation = value
    description = ""
    metadata: list[Any] = []
    required = True
    if isinstance(value, FieldInfo):
        raise WorkflowError(
            f"inline field {name!r}: Field(...) alone does not say "
            "the type; write (str, Field(description=...)) or use "
            f"add_field(..., {name!r}, str, description=...)")
    if isinstance(value, tuple):
        if len(value) != 2:
            raise WorkflowError(
                f"inline field {name!r}: write a type, or a tuple of "
                "(type, Field(...)), for example "
                "(str, Field(description='Full name.'))")
        annotation, options = value
        if isinstance(options, FieldInfo):
            description = options.description or ""
            metadata = list(options.metadata)
            required = (options.default is PydanticUndefined
                        and options.default_factory is None)
        elif isinstance(options, dict):
            unknown = sorted(set(options) - {"description", "required",
                                             "pattern"})
            if unknown:
                raise WorkflowError(
                    f"inline field {name!r}: unknown option(s) "
                    f"{', '.join(unknown)}; use description, required, "
                    "or pattern")
            description = str(options.get("description", ""))
            required = bool(options.get("required", True))
            if options.get("pattern"):
                metadata = [SimpleNamespace(pattern=options["pattern"])]
        else:
            raise WorkflowError(
                f"inline field {name!r}: second tuple item must be "
                "Field(...) or a dict of description, required, pattern")
    info = SimpleNamespace(annotation=annotation, description=description,
                           metadata=metadata,
                           is_required=lambda: required)
    return _field_spec(name, info)


def _option(value: Any, kind: type, label: str) -> Any:
    """Typed option object, or a dict of its fields, or the default."""
    if value is None:
        return kind()
    if isinstance(value, kind):
        return value
    if isinstance(value, dict):
        try:
            return kind(**value)
        except Exception as exc:
            raise WorkflowError(f"invalid {label}: {exc}") from exc
    raise WorkflowError(
        f"{label} must be {kind.__name__}(...) or a dict, got {value!r}")
