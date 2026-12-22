"""Cross-document conflict resolution, deliberately small.

Accepted extractions from every document in a batch enter here as
candidates. The rules are deterministic and auditable:

- The highest authority rank wins. Authority is declared per document type:
  the document class rank, or equal ranks under the manual policy.
- If the top rank disagrees with itself, the field is a conflict
  and escalates. Arrival order never decides.
- Agreement from other documents is counted as corroboration.
- Lower-ranked differing values are recorded as superseded, never
  silently dropped.

The interface is a protocol, so a richer revision ledger can plug
in later as an optional integration without changing the workflow.
"""
from __future__ import annotations

import re
from typing import Any, Protocol, runtime_checkable

from .results import FieldCandidate, ResolvedField


def normalize(value: Any) -> Any:
    """Comparison form: case and spacing aside, numbers as numbers."""
    if isinstance(value, str):
        text = re.sub(r"\s+", " ", value).strip().lower()
        text = text.replace("$", "").replace(",", "")
        try:
            number = float(text)
        except ValueError:
            return text
        return int(number) if number.is_integer() else number
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return tuple(normalize(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, normalize(item))
                            for key, item in value.items()))
    return value


@runtime_checkable
class ConflictResolver(Protocol):
    def resolve(self, candidates: list[FieldCandidate]
                ) -> tuple[dict[str, ResolvedField], list[str]]:
        ...


class DeterministicResolver:
    """Highest authority wins; equal-rank disagreement escalates."""

    def resolve(self, candidates: list[FieldCandidate]
                ) -> tuple[dict[str, ResolvedField], list[str]]:
        by_field: dict[str, list[FieldCandidate]] = {}
        for candidate in candidates:
            by_field.setdefault(candidate.field, []).append(candidate)
        resolved: dict[str, ResolvedField] = {}
        conflicts: list[str] = []
        for field_name, group in by_field.items():
            top_authority = max(item.authority for item in group)
            top = [item for item in group if item.authority == top_authority]
            lower = [item for item in group if item.authority < top_authority]
            distinct: dict[Any, list[FieldCandidate]] = {}
            for item in top:
                distinct.setdefault(normalize(item.value), []).append(item)
            if len(distinct) > 1:
                conflicts.append(field_name)
                resolved[field_name] = ResolvedField(
                    field=field_name, value=None, status="conflict",
                    authority=top_authority,
                    sources=sorted({item.doc_id for item in top}),
                    contenders=top,
                    superseded=[item for item in lower
                                if normalize(item.value) not in distinct],
                )
                continue
            winner_value = top[0].value
            agreeing = [item for item in group
                        if normalize(item.value) == normalize(winner_value)]
            resolved[field_name] = ResolvedField(
                field=field_name, value=winner_value, status="resolved",
                authority=top_authority,
                sources=sorted({item.doc_id for item in agreeing}),
                corroborations=max(0, len({item.doc_id for item in agreeing}) - 1),
                superseded=[item for item in lower
                            if normalize(item.value) != normalize(winner_value)],
            )
        return resolved, sorted(conflicts)
