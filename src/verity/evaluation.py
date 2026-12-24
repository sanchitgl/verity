"""Gold-set evaluation for a workflow.

A dataset is a folder with a ``cases.json`` manifest and the sample
documents it names. Each case records the expected class, the
expected field values, and optionally planted error fields: fields
where the extractor is scripted or expected to produce a wrong
value, so the validation catch rate can be measured instead of
assumed.

Metrics: classification accuracy, field extraction accuracy over
expected fields, evidence verbatim rate over extracted values,
validation catch rate over planted errors, and escalation rate.
Run the same dataset after every model or prompt change; a metric
that moves the wrong way is a regression, whatever the demo says.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .documents import load_document
from .workflow import Workflow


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


class EvalCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    expected_class: str
    predicted_class: str
    status: str
    exact_match: bool | None = None
    field_results: dict[str, bool] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: int
    labeled_cases: int = 0
    finalized_labeled: int = 0
    incorrect_finalizations: int = 0
    coverage: float | None = None
    selective_risk: float | None = None
    classification_accuracy: float
    field_accuracy: float
    evidence_verbatim_rate: float
    validation_catch_rate: float | None
    escalation_rate: float
    results: list[EvalCaseResult] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def summary(self) -> str:
        catch = ("n/a" if self.validation_catch_rate is None
                 else f"{self.validation_catch_rate:.3f}")
        risk = ("n/a" if self.selective_risk is None
                else f"{self.selective_risk:.3f}")
        return "\n".join([
            f"cases: {self.cases}",
            f"finalized labeled cases: {self.finalized_labeled}/{self.labeled_cases}",
            f"incorrect finalizations: {self.incorrect_finalizations}",
            f"selective risk (exact): {risk}",
            f"classification accuracy: {self.classification_accuracy:.3f}",
            f"field accuracy: {self.field_accuracy:.3f}",
            f"evidence verbatim rate: {self.evidence_verbatim_rate:.3f}",
            f"validation catch rate: {catch}",
            f"escalation rate: {self.escalation_rate:.3f}",
        ])


def load_cases(dataset_dir: str | Path) -> list[dict[str, Any]]:
    folder = Path(dataset_dir)
    manifest = folder / "cases.json"
    if not manifest.exists():
        raise FileNotFoundError(f"no cases.json manifest in {folder}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{manifest} must list at least one case")
    return cases


def run_evals(workflow: Workflow, dataset_dir: str | Path) -> EvalReport:
    folder = Path(dataset_dir)
    cases = load_cases(folder)
    results: list[EvalCaseResult] = []
    class_hits = 0
    field_total = field_hits = 0
    verbatim_total = verbatim_hits = 0
    planted_total = planted_caught = 0
    escalations = 0
    for case in cases:
        document = load_document(folder / case["file"])
        outcome = workflow.run_one(document)
        doc = outcome.documents[0]
        expected_class = str(case.get("expected_class", ""))
        if doc.document_class == expected_class:
            class_hits += 1
        if outcome.status != "finalize":
            escalations += 1
        # Measure automation errors independently of the legacy fuzzy matcher.
        # Identifiers with leading zeros and booleans must retain their types.
        exact = doc.document_class == expected_class if expected_class else None
        field_results: dict[str, bool] = {}
        for name, expected in case.get("expected_fields", {}).items():
            field_total += 1
            actual = doc.fields[name].value if name in doc.fields else None
            matches = (name in doc.fields and
                       json.dumps(actual, sort_keys=True) ==
                       json.dumps(expected, sort_keys=True))
            exact = matches if exact is None else exact and matches
            hit = normalize(actual) == normalize(expected)
            field_results[name] = hit
            field_hits += int(hit)
        for item in doc.fields.values():
            if item.value is not None and item.evidence.verbatim is not None:
                verbatim_total += 1
                verbatim_hits += int(item.evidence.verbatim)
        for name in case.get("planted_error_fields", []):
            planted_total += 1
            item = doc.fields.get(name)
            if item is not None and item.status == "rejected":
                planted_caught += 1
        results.append(EvalCaseResult(
            case_id=str(case.get("id", case["file"])),
            expected_class=expected_class,
            predicted_class=doc.document_class,
            status=outcome.status,
            exact_match=exact, field_results=field_results,
            reasons=outcome.reasons))
    total = len(cases)
    labeled = [row for row in results if row.exact_match is not None]
    finalized = [row for row in labeled if row.status == "finalize"]
    errors = sum(row.exact_match is False for row in finalized)
    return EvalReport(
        cases=total,
        labeled_cases=len(labeled),
        finalized_labeled=len(finalized),
        incorrect_finalizations=errors,
        coverage=len(finalized) / len(labeled) if labeled else None,
        selective_risk=errors / len(finalized) if finalized else None,
        classification_accuracy=class_hits / total,
        field_accuracy=field_hits / field_total if field_total else 1.0,
        evidence_verbatim_rate=verbatim_hits / verbatim_total if verbatim_total else 1.0,
        validation_catch_rate=(planted_caught / planted_total
                               if planted_total else None),
        escalation_rate=escalations / total,
        results=results,
    )
