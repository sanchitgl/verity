"""Pydantic schemas generated from config, one per stage output.

The extraction schema is the reliability core. For each document
class, the configured fields become a generated Pydantic model in
which every field is a nested evidence model: a strictly typed
value, a verbatim quote, a page, and a confidence. Model output is
validated against that generated model, so a string where an
integer belongs, a date that is not a date, a value outside the
allowed enum, or a missing quote fails with the exact field path,
and those structured errors are what the repair retry feeds back.

Values are nullable in the schema even for required fields. A
model that cannot find a required field must say null and let the
deterministic layer route to human review; forcing a non-null
value would reward invention.
"""
from __future__ import annotations

import datetime
from typing import Annotated, Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    create_model,
)

from .config import DocumentClass, FieldConfig, WorkflowConfig

# Extra keys are forbidden everywhere. Scalar strictness comes from
# StrictStr, StrictInt, and StrictBool field types, so a boolean
# cannot pose as an integer and a number cannot pose as a string.
# Model-level strict mode stays off so ISO date strings parse into
# dates and integer confidences parse into floats.
_STRICT = ConfigDict(extra="forbid")


def _scalar_annotation(kind: str, values: list[str], pattern: str) -> Any:
    if kind == "enum":
        return Literal[tuple(values)]  # type: ignore[valid-type]
    if kind == "string":
        if pattern:
            return Annotated[StrictStr,
                             StringConstraints(pattern=pattern)]
        return StrictStr
    if kind == "integer":
        return StrictInt
    if kind == "number":
        return Annotated[float, Field(allow_inf_nan=False)]
    if kind == "boolean":
        return StrictBool
    if kind == "date":
        return datetime.date
    return StrictStr  # pragma: no cover, config validation prevents this


def _item_model(field_config: FieldConfig) -> type[BaseModel]:
    """Nested object shape for a list of contracts.

    Item fields are plain typed values. Evidence wraps the whole
    list field, so the quote must support every item; per-item
    evidence is not claimed.
    """
    members: dict[str, Any] = {}
    for item in field_config.item_fields:
        annotation = _value_annotation(item)
        if item.required:
            # _value_annotation is nullable for top-level fields so a
            # missing value routes to review. Inside a list item the
            # item either is that object or is wrong, so required
            # members stay non-null.
            annotation = _non_null(annotation)
        members[item.name] = (annotation, ...)
    return create_model(f"{field_config.name}_item", __config__=_STRICT,
                        **members)


def _non_null(annotation: Any) -> Any:
    args = [arg for arg in getattr(annotation, "__args__", ())
            if arg is not type(None)]
    if len(args) == 1 and len(args) != len(getattr(annotation, "__args__", ())):
        return args[0]
    return annotation


def _value_annotation(field_config: FieldConfig) -> Any:
    if field_config.type == "list":
        if field_config.item_fields:
            base: Any = list[_item_model(field_config)]  # type: ignore[valid-type]
        else:
            item = _scalar_annotation(field_config.item_type or "string",
                                      field_config.values,
                                      field_config.pattern)
            base = list[item]  # type: ignore[valid-type]
    elif field_config.type == "enum" or field_config.values:
        base = _scalar_annotation("enum", field_config.values, "")
    else:
        base = _scalar_annotation(field_config.type, [],
                                  field_config.pattern)
    return Optional[base]


def evidence_model(field_config: FieldConfig) -> type[BaseModel]:
    """The nested evidence model for one configured field."""
    return create_model(
        f"{field_config.name}_evidence",
        __config__=_STRICT,
        value=(_value_annotation(field_config), ...),
        quote=(StrictStr, ...),
        page=(Optional[Annotated[StrictInt, Field(ge=1)]], ...),
        confidence=(Annotated[float, Field(ge=0.0, le=1.0)], ...),
    )


def extraction_model(document_class: DocumentClass) -> type[BaseModel]:
    """Generated extraction output model for one document class."""
    fields_model = create_model(
        f"{document_class.name}_fields",
        __config__=_STRICT,
        **{item.name: (evidence_model(item), ...) for item in document_class.fields},
    )
    return create_model(
        f"{document_class.name}_extraction",
        __config__=_STRICT,
        fields=(fields_model, ...),
    )


class ClassificationOutput(BaseModel):
    model_config = _STRICT

    document_class: StrictStr
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: StrictStr = ""


def classification_model(config: WorkflowConfig) -> type[BaseModel]:
    labels = tuple([item.name for item in config.classes] + ["unknown"])
    return create_model(
        "classification_output",
        __config__=_STRICT,
        document_class=(Literal[labels], ...),  # type: ignore[valid-type]
        confidence=(Annotated[float, Field(ge=0.0, le=1.0)], ...),
        rationale=(StrictStr, ""),
    )


class OrientationPageOutput(BaseModel):
    model_config = _STRICT

    page: Annotated[StrictInt, Field(ge=1)]
    rotation: Literal[0, 90, 180, 270]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: StrictStr = ""


class OrientationOutput(BaseModel):
    model_config = _STRICT

    pages: list[OrientationPageOutput]


class ValidationItemOutput(BaseModel):
    model_config = _STRICT

    field: StrictStr
    supported: StrictBool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: StrictStr = ""


class ValidationOutput(BaseModel):
    model_config = _STRICT

    results: list[ValidationItemOutput]


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for provider structured-output modes."""
    return model.model_json_schema()
