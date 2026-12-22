"""Prompt generation from the declared workflow.

Prompts put the stable part first: instructions, class
descriptions, and field definitions, with the document last. A
provider with prompt caching can reuse the stable prefix across
documents in the same workflow.

Every extraction field carries evidence by construction. The contract
declares fields; the generated schema requires a value, a
verbatim quote, a page, and a confidence for each one, and the
prompt says so in plain words.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from ._spec import _DocumentSpec, _WorkflowSpec
from .documents import DocumentInput
from .providers import Message

PROMPT_VERSION = "verity-prompts-v1"


def orientation_messages(document: DocumentInput) -> list[Message]:
    system = (
        "You detect page orientation for scanned documents. For each page, "
        "report how far clockwise the page is rotated from upright: 0, 90, "
        "180, or 270 degrees. Judge from the text direction and layout. "
        "When a page reads normally, report 0.\n\n"
        "Respond with JSON only, shaped as {\"pages\": [{\"page\": <number>, "
        "\"rotation\": <0, 90, 180, or 270>, \"confidence\": <0 to 1>, "
        "\"reason\": <one sentence>}]} with one entry per page."
    )
    user = f"Document {document.doc_id}:\n\n{document.render()}"
    return [Message(role="system", content=system),
            Message(role="user", content=user)]


def classification_messages(spec: _WorkflowSpec,
                            document: DocumentInput) -> list[Message]:
    catalog = "\n".join(
        f"- {item.name}: {item.description or 'no description given'}"
        for item in spec.classes)
    system = (
        "You classify documents for a document intelligence workflow. "
        "Choose exactly one document class from the catalog, or "
        "\"unknown\" when none of them fits. Judge by what the document "
        "is, not by which class is closest.\n\n"
        f"Document classes:\n{catalog}\n\n"
        "Respond with JSON only: {\"document_class\": <label>, "
        "\"confidence\": <0 to 1>, \"rationale\": <one sentence>}."
    )
    user = f"Document {document.doc_id}:\n\n{document.render()}"
    return [Message(role="system", content=system),
            Message(role="user", content=user)]


def _type_label(item: Any) -> str:
    if item.type != "list":
        return item.type
    if item.item_fields:
        members = ", ".join(
            f"{member.name}: {_type_label(member)}"
            for member in item.item_fields)
        return f"list of objects with {members}"
    return f"list of {item.item_type}"


def extraction_messages(document_spec: _DocumentSpec,
                        document: DocumentInput) -> list[Message]:
    field_lines = []
    for item in document_spec.fields:
        required = "required" if item.required else "optional"
        line = f"- {item.name} ({_type_label(item)}, {required}): {item.description}"
        if item.values:
            line += f" Allowed values: {', '.join(item.values)}."
        if item.pattern:
            line += f" Must match pattern {item.pattern}."
        if item.type == "date" or item.item_type == "date":
            line += " Use YYYY-MM-DD."
        if item.type == "list":
            line += (" The evidence quote must support every item "
                     "in the list.")
        field_lines.append(line)
    system = (
        f"You extract structured fields from a {document_spec.name} document. "
        f"{document_spec.description}\n\n"
        "Fields to extract:\n" + "\n".join(field_lines) + "\n\n"
        "For every field, return the value and its evidence: a verbatim "
        "quote copied character for character from the document, the page "
        "number the quote appears on, and your confidence from 0 to 1. "
        "Never invent a value. When a field is absent, return value null, "
        "quote as an empty string, page null, and confidence 0.\n\n"
        "Respond with JSON only, shaped as {\"fields\": {<field name>: "
        "{\"value\": ..., \"quote\": ..., \"page\": ..., \"confidence\": ...}}}."
    )
    user = f"Document {document.doc_id}:\n\n{document.render()}"
    return [Message(role="system", content=system),
            Message(role="user", content=user)]


def validation_messages(document_spec: _DocumentSpec,
                        extractions: Mapping[str, Mapping[str, Any]]) -> list[Message]:
    items = []
    for item in document_spec.fields:
        entry = extractions.get(item.name, {})
        items.append({
            "field": item.name,
            "meaning": item.description,
            "value": entry.get("value"),
            "evidence_quote": entry.get("quote", ""),
            "page": entry.get("page"),
        })
    system = (
        "You validate extracted fields against their evidence. For each "
        "field, decide whether the evidence quote actually supports the "
        "extracted value for the stated meaning. A quote about a "
        "different person, date, or amount does not support the value, "
        "even when the value appears somewhere in the quote. Be strict: "
        "when the quote does not clearly establish the value, mark it "
        "unsupported.\n\n"
        "Respond with JSON only, shaped as {\"results\": [{\"field\": ..., "
        "\"supported\": true or false, \"confidence\": 0 to 1, "
        "\"reason\": <one sentence>}]} with one result per field."
    )
    user = "Fields to validate:\n" + json.dumps(items, indent=2, default=str)
    return [Message(role="system", content=system),
            Message(role="user", content=user)]


def repair_messages(messages: list[Message], bad_output: str,
                    error: str) -> list[Message]:
    """One repair turn: the structured errors and bad output go back."""
    return [*messages,
            Message(role="assistant", content=bad_output),
            Message(role="user", content=(
                f"That output failed validation:\n{error}\n"
                "Respond again with JSON only, fixing every listed problem "
                "and matching the requested shape exactly."))]
