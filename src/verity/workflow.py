"""The pipeline: orient, classify, extract, verify, validate, resolve.

Reliability is the design center, and it is enforced in layers,
cheapest and most deterministic first:

1. Config is validated by Pydantic before anything runs, including
   which stages are enabled. A disabled stage makes zero model
   calls and is audited as skipped by config.
2. Every model output is validated against a Pydantic schema
   generated from the config. Structured field-level errors go
   back for exactly one repair retry; after that the document
   routes to human review with the errors attached.
3. Deterministic evidence verification runs before any model
   validation: verbatim quote on the cited page, required fields,
   cross-field rules. No model opinion can override a failed
   deterministic check.
4. Model validation then asks whether the evidence supports the
   value, with its own confidence threshold.
5. Cross-document conflicts resolve by configured authority or
   escalate. Arrival order never decides.
6. Anything uncertain abstains to human review with reasons:
   low confidence at any stage, unknown class, missing required
   field, non-verbatim evidence, validator rejection, unresolved
   conflict, or a failed model call. The pipeline reports; it does
   not guess, and it never fails open.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import time
from typing import Any, Mapping

from pydantic import BaseModel, ValidationError

from .api import build_workflow_config
from .config import ConfigError, DocumentClass, ResolverConfig, Stage, WorkflowConfig
from .documents import DocumentInput
from .prompts import (
    PROMPT_VERSION,
    classification_messages,
    extraction_messages,
    orientation_messages,
    repair_messages,
    validation_messages,
)
from .providers import Message, ProviderError, build_provider
from .resolver import ConflictResolver, DeterministicResolver
from .results import (
    AuditEntry,
    ClassificationResult,
    DocumentResult,
    EvidenceSpan,
    FieldCandidate,
    FieldResult,
    OrientationDecision,
    ValidationVerdict,
    WorkflowResult,
)
from .schemas import (
    OrientationOutput,
    ValidationOutput,
    classification_model,
    extraction_model,
    json_schema,
)


class StructuredOutputError(ValueError):
    """Model output could not be parsed or failed schema validation."""


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences
    and surrounding prose, but nothing else."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            raise StructuredOutputError("output contains no JSON object") from None
        try:
            parsed = json.loads(stripped[start:end + 1])
        except json.JSONDecodeError as exc:
            raise StructuredOutputError(f"output is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise StructuredOutputError("output JSON is not an object")
    return parsed


def format_errors(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        path = ".".join(str(part) for part in error["loc"]) or "output"
        lines.append(f"{path}: {error['msg']}")
    return "\n".join(lines)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check_verbatim(quote: str, page_text: str | None) -> bool | None:
    """True when the quote appears in the page, whitespace aside.
    None when there is no page text to check against."""
    if page_text is None:
        return None
    if not quote.strip():
        return False
    return _normalize_space(quote) in _normalize_space(page_text)


def _is_missing(value: Any) -> bool:
    """Null, blank text, and an empty list all mean not found."""
    return (value is None
            or (isinstance(value, str) and not value.strip())
            or (isinstance(value, list) and not value))


class Workflow:
    """A configured document intelligence workflow.

    Two construction paths, one pipeline. In code, the primary
    interface::

        workflow = Workflow(
            name="dependent_verification",
            classes=[DocumentType("marriage_certificate", "...",
                                  MarriageCertificate, authority=2)],
            classification=Model("ollama/llama3.2:1b"),
            extraction=Model("gpt-4o"),
            validation=Model("claude-sonnet-4-5"),
            stages=Stages(orientation=False),
        )

    From a config file or a validated config object, the
    deployment layer::

        workflow = Workflow.from_toml("workflow.toml")
        workflow = Workflow(WorkflowConfig.from_toml("workflow.toml"))

    Both build the same validated ``WorkflowConfig``. Providers
    are built from it, one per enabled model stage, and can be
    overridden in code through ``providers`` for tests or custom
    transports. A provider with a ``decide`` method and no
    ``complete`` method is used as a decision service for
    orientation, classification, and validation.
    """

    def __init__(self, config: WorkflowConfig | None = None,
                 providers: Mapping[str, Any] | None = None,
                 resolver: ConflictResolver | ResolverConfig | Any | None = None,
                 **kwargs: Any):
        if config is not None and kwargs:
            raise ConfigError(
                "pass either a WorkflowConfig or keyword construction "
                "(classes, models, stages), not both")
        if config is None:
            if isinstance(resolver, (ResolverConfig, dict)):
                kwargs.setdefault("resolver_config", resolver)
                resolver = None
            config = build_workflow_config(**kwargs)
        elif isinstance(resolver, (ResolverConfig, dict)):
            raise ConfigError(
                "resolver config belongs in the WorkflowConfig on the "
                "config path; pass a resolver object to override "
                "conflict resolution in code")
        self.config = config
        overrides = dict(providers or {})
        self.providers: dict[str, Any] = {}
        for stage in (Stage.ORIENTATION, Stage.CLASSIFICATION,
                      Stage.EXTRACTION, Stage.VALIDATION):
            if not config.stages.enabled(stage):
                continue
            if stage.value in overrides:
                self.providers[stage.value] = overrides[stage.value]
            else:
                self.providers[stage.value] = build_provider(
                    config.model_for(stage))
        self.resolver = resolver or DeterministicResolver()
        self._extraction_models: dict[str, type[BaseModel]] = {}

    @classmethod
    def from_toml(cls, path: str) -> "Workflow":
        return cls(WorkflowConfig.from_toml(path))

    # audit helpers

    def _audit(self, audit: list[AuditEntry], stage: Stage, doc_id: str,
               decision: str, **kwargs: Any) -> None:
        audit.append(AuditEntry(stage=stage.value, doc_id=doc_id,
                                prompt_version=PROMPT_VERSION,
                                decision=decision, **kwargs))

    def _skip(self, audit: list[AuditEntry], stage: Stage, doc_id: str) -> None:
        self._audit(audit, stage, doc_id, "skipped by config")

    # structured model calls

    def _call_structured(self, stage: Stage, doc_id: str,
                         messages: list[Message], model: type[BaseModel],
                         audit: list[AuditEntry],
                         calls: dict[str, int]) -> BaseModel:
        """One structured model call, Pydantic validated, one repair."""
        provider = self.providers[stage.value]
        current = messages
        last_error = ""
        for attempt in (1, 2):
            started = time.perf_counter()
            calls[stage.value] = calls.get(stage.value, 0) + 1
            response = provider.complete(current, response_schema=json_schema(model),
                                         stage=stage.value)
            latency = response.latency_ms or (time.perf_counter() - started) * 1000
            entry = AuditEntry(
                stage=stage.value, doc_id=doc_id, provider=response.provider,
                model=response.model, prompt_version=PROMPT_VERSION,
                input_hash=_hash_text("\n".join(m.content for m in current)),
                output_summary=response.text[:200], latency_ms=round(latency, 3),
                attempt=attempt, decision="")
            audit.append(entry)
            try:
                parsed = model.model_validate(parse_json_object(response.text))
            except StructuredOutputError as exc:
                last_error = str(exc)
            except ValidationError as exc:
                last_error = format_errors(exc)
            else:
                entry.decision = "accepted"
                return parsed
            entry.decision = f"structured output rejected: {last_error}"
            if attempt == 1:
                current = repair_messages(messages, response.text, last_error)
        raise StructuredOutputError(
            f"{stage.value} output unusable after one repair retry: {last_error}")

    def _decide(self, stage: Stage, doc_id: str, payload: dict[str, Any],
                audit: list[AuditEntry], calls: dict[str, int]) -> Any:
        provider = self.providers[stage.value]
        calls[stage.value] = calls.get(stage.value, 0) + 1
        result = provider.decide(payload, stage=stage.value)
        self._audit(audit, stage, doc_id, "accepted",
                    provider=result.provider, model=result.model,
                    input_hash=_hash_text(json.dumps(payload, sort_keys=True,
                                                     default=str)),
                    output_summary=f"{result.label} at {result.confidence}",
                    latency_ms=round(result.latency_ms, 3))
        return result

    def _uses_decision(self, stage: Stage) -> bool:
        """Decision shape when config says so, or the provider only decides."""
        provider = self.providers[stage.value]
        interface = self.config.model_for(stage).interface
        if interface == "decision":
            return True
        if interface == "chat":
            return False
        return not hasattr(provider, "complete")

    # stages

    def _orient(self, document: DocumentInput, audit: list[AuditEntry],
                calls: dict[str, int]) -> list[OrientationDecision]:
        found: dict[int, tuple[int, float, str]] = {}
        if not self._uses_decision(Stage.ORIENTATION):
            output = self._call_structured(
                Stage.ORIENTATION, document.doc_id,
                orientation_messages(document), OrientationOutput, audit, calls)
            assert isinstance(output, OrientationOutput)
            for item in output.pages:
                found[item.page] = (item.rotation, item.confidence, item.reason)
        else:
            for page in document.pages:
                payload = {
                    "stage": "orientation", "task": "orientation_detection",
                    "input": {"doc_id": document.doc_id, "page": page.number,
                              "text": page.text, "image_ref": page.image_ref,
                              "known_rotation": page.rotation},
                }
                result = self._decide(Stage.ORIENTATION, document.doc_id,
                                      payload, audit, calls)
                try:
                    rotation = int(result.label)
                except ValueError:
                    raise StructuredOutputError(
                        f"orientation decision label must be 0, 90, 180, or 270, "
                        f"got {result.label!r}") from None
                if rotation not in (0, 90, 180, 270):
                    raise StructuredOutputError(
                        f"orientation decision label must be 0, 90, 180, or 270, "
                        f"got {result.label!r}")
                found[page.number] = (rotation, result.confidence, result.reason)
        decisions = []
        for page in document.pages:
            if page.number not in found:
                raise StructuredOutputError(
                    f"orientation output is missing page {page.number}")
            rotation, confidence, reason = found[page.number]
            decisions.append(OrientationDecision(
                page=page.number, detected_rotation=rotation,  # type: ignore[arg-type]
                correction=(-rotation) % 360,  # type: ignore[arg-type]
                confidence=confidence, reason=reason))
        return decisions

    def _classify(self, document: DocumentInput, audit: list[AuditEntry],
                  calls: dict[str, int]) -> ClassificationResult:
        if not self._uses_decision(Stage.CLASSIFICATION):
            output = self._call_structured(
                Stage.CLASSIFICATION, document.doc_id,
                classification_messages(self.config, document),
                classification_model(self.config), audit, calls)
            return ClassificationResult(
                document_class=output.document_class,  # type: ignore[attr-defined]
                confidence=output.confidence,  # type: ignore[attr-defined]
                rationale=output.rationale, source="model")  # type: ignore[attr-defined]
        payload = {
            "stage": "classification", "task": "document_classification",
            "input": {
                "doc_id": document.doc_id,
                "classes": [{"name": item.name, "description": item.description}
                            for item in self.config.classes],
                "text": document.render(),
            },
        }
        result = self._decide(Stage.CLASSIFICATION, document.doc_id,
                              payload, audit, calls)
        allowed = [item.name for item in self.config.classes] + ["unknown"]
        if result.label not in allowed:
            raise StructuredOutputError(
                f"classification decision label must be one of "
                f"{', '.join(allowed)}, got {result.label!r}")
        return ClassificationResult(document_class=result.label,
                                    confidence=result.confidence,
                                    rationale=result.reason, source="decision")

    def _extract(self, document: DocumentInput, document_class: DocumentClass,
                 audit: list[AuditEntry],
                 calls: dict[str, int]) -> dict[str, dict[str, Any]]:
        provider = self.providers[Stage.EXTRACTION.value]
        if not hasattr(provider, "complete"):
            raise ProviderError(
                "the extraction stage needs a chat provider with a complete "
                "method; decision services cannot extract fields and evidence")
        model = self._extraction_models.get(document_class.name)
        if model is None:
            model = extraction_model(document_class)
            self._extraction_models[document_class.name] = model
        output = self._call_structured(
            Stage.EXTRACTION, document.doc_id,
            extraction_messages(document_class, document), model, audit, calls)
        dumped = output.model_dump(mode="json")
        return dumped["fields"]

    def _validate_with_model(self, document: DocumentInput,
                             document_class: DocumentClass,
                             extractions: Mapping[str, Mapping[str, Any]],
                             audit: list[AuditEntry],
                             calls: dict[str, int]) -> dict[str, ValidationVerdict]:
        names = [item.name for item in document_class.fields]
        if not self._uses_decision(Stage.VALIDATION):
            output = self._call_structured(
                Stage.VALIDATION, document.doc_id,
                validation_messages(document_class, extractions),
                ValidationOutput, audit, calls)
            assert isinstance(output, ValidationOutput)
            verdicts: dict[str, ValidationVerdict] = {}
            for item in output.results:
                if item.field not in names:
                    raise StructuredOutputError(
                        f"validation result has an unknown field: {item.field!r}")
                verdicts[item.field] = ValidationVerdict(
                    supported=item.supported, confidence=item.confidence,
                    reason=item.reason)
            missing = [name for name in names if name not in verdicts]
            if missing:
                raise StructuredOutputError(
                    f"validation results are missing fields: {', '.join(missing)}")
            return verdicts
        verdicts = {}
        for item in document_class.fields:
            entry = extractions.get(item.name, {})
            payload = {
                "stage": "validation", "task": "evidence_support",
                "input": {"doc_id": document.doc_id, "field": item.name,
                          "meaning": item.description, "value": entry.get("value"),
                          "evidence_quote": entry.get("quote", ""),
                          "page": entry.get("page")},
            }
            result = self._decide(Stage.VALIDATION, document.doc_id,
                                  payload, audit, calls)
            supported = result.supported
            if supported is None:
                supported = result.label.lower() in {"supported", "yes", "true", "pass"}
            verdicts[item.name] = ValidationVerdict(
                supported=supported, confidence=result.confidence,
                reason=result.reason)
        return verdicts

    # deterministic verification

    def _deterministic_problems(self, document: DocumentInput,
                                document_class: DocumentClass,
                                extractions: Mapping[str, Mapping[str, Any]],
                                result: DocumentResult) -> None:
        """Verbatim, required, and cross-field checks. No model involved.

        Type, pattern, and enum checks already happened in the
        generated Pydantic schema; this layer checks what a schema
        cannot: that the quote is really on the cited page, that
        required fields were found, and that configured cross-field
        rules hold.
        """
        for item in document_class.fields:
            entry = extractions[item.name]
            field_result = result.fields[item.name]
            value = entry["value"]
            if _is_missing(value):
                if item.required:
                    field_result.problems.append(
                        f"required field {item.name} was not found")
                continue
            verbatim = check_verbatim(entry["quote"],
                                      document.page_text(entry["page"]))
            field_result.evidence.verbatim = verbatim
            if verbatim is False:
                field_result.problems.append(
                    f"evidence quote for {item.name} does not appear verbatim "
                    f"on page {entry['page']}")
            elif verbatim is None and self.config.evidence.require_verbatim:
                field_result.problems.append(
                    f"evidence for {item.name} cannot be verified: "
                    f"page {entry['page']} text is unavailable")
        for rule in document_class.rules:
            first = extractions.get(rule.field, {}).get("value")
            second = extractions.get(rule.other, {}).get("value")
            if first is None or second is None:
                continue
            try:
                first_date = datetime.date.fromisoformat(str(first))
                second_date = datetime.date.fromisoformat(str(second))
            except ValueError:
                result.fields[rule.field].problems.append(
                    f"cross-field rule {rule.kind} needs dates, got "
                    f"{rule.field}={first!r} and {rule.other}={second!r}")
                continue
            if not first_date < second_date:
                result.fields[rule.field].problems.append(
                    f"{rule.field} ({first}) must be before "
                    f"{rule.other} ({second})")

    # Per-document pipeline

    def _process_document(self, document: DocumentInput,
                          audit: list[AuditEntry],
                          calls: dict[str, int]) -> DocumentResult:
        config = self.config
        stages = config.stages
        result = DocumentResult(doc_id=document.doc_id)

        if stages.orientation:
            try:
                result.orientation = self._orient(document, audit, calls)
            except (ProviderError, StructuredOutputError) as exc:
                result.reasons.append(f"orientation failed: {exc}")
                return result
            for decision in result.orientation:
                if decision.confidence < config.thresholds.orientation_min_confidence:
                    result.reasons.append(
                        f"orientation confidence {decision.confidence:.2f} for "
                        f"page {decision.page} is below the threshold "
                        f"{config.thresholds.orientation_min_confidence:.2f}")
            if result.reasons:
                return result
        else:
            self._skip(audit, Stage.ORIENTATION, document.doc_id)

        if stages.classification:
            try:
                classification = self._classify(document, audit, calls)
            except (ProviderError, StructuredOutputError) as exc:
                result.reasons.append(f"classification failed: {exc}")
                return result
        else:
            self._skip(audit, Stage.CLASSIFICATION, document.doc_id)
            classification = ClassificationResult(
                document_class=config.fixed_class or "unknown",
                confidence=1.0, rationale="classification stage disabled",
                source="fixed" if config.fixed_class else "skipped")
        result.classification = classification
        label = classification.document_class
        result.document_class = label
        if label == "unknown":
            if config.thresholds.review_unknown_class:
                result.reasons.append("document did not match any configured class")
            else:
                result.status = "finalize"
            return result
        if classification.confidence < config.thresholds.classification_min_confidence:
            result.reasons.append(
                f"classification confidence {classification.confidence:.2f} is "
                f"below the threshold "
                f"{config.thresholds.classification_min_confidence:.2f}")
            return result
        document_class = config.document_class(label)
        assert document_class is not None

        if not stages.extraction:
            self._skip(audit, Stage.EXTRACTION, document.doc_id)
            for stage in (Stage.EVIDENCE_VERIFICATION, Stage.VALIDATION):
                if not stages.enabled(stage):
                    self._skip(audit, stage, document.doc_id)
            result.status = "finalize"
            return result
        if not document_class.fields:
            result.status = "finalize"
            return result
        try:
            extractions = self._extract(document, document_class, audit, calls)
        except (ProviderError, StructuredOutputError) as exc:
            result.reasons.append(f"extraction failed: {exc}")
            return result

        for item in document_class.fields:
            entry = extractions[item.name]
            result.fields[item.name] = FieldResult(
                name=item.name, value=entry["value"],
                evidence=EvidenceSpan(quote=entry["quote"], page=entry["page"]),
                confidence=entry["confidence"])

        if stages.evidence_verification:
            self._deterministic_problems(document, document_class,
                                         extractions, result)
            problems = sum(len(item.problems) for item in result.fields.values())
            self._audit(audit, Stage.EVIDENCE_VERIFICATION, document.doc_id,
                        "problems found" if problems else "passed",
                        provider="deterministic",
                        output_summary=f"{problems} deterministic problems")
        else:
            self._skip(audit, Stage.EVIDENCE_VERIFICATION, document.doc_id)

        verdicts: dict[str, ValidationVerdict] = {}
        if stages.validation:
            try:
                verdicts = self._validate_with_model(
                    document, document_class, extractions, audit, calls)
            except (ProviderError, StructuredOutputError) as exc:
                result.reasons.append(f"validation failed: {exc}")
                return result
        else:
            self._skip(audit, Stage.VALIDATION, document.doc_id)

        for item in document_class.fields:
            field_result = result.fields[item.name]
            entry = extractions[item.name]
            if not _is_missing(entry["value"]) and \
                    entry["confidence"] < config.thresholds.field_min_confidence:
                field_result.problems.append(
                    f"extraction confidence {entry['confidence']:.2f} for "
                    f"{item.name} is below the threshold "
                    f"{config.thresholds.field_min_confidence:.2f}")
            verdict = verdicts.get(item.name)
            if verdict is not None:
                field_result.validation = verdict
                if not _is_missing(entry["value"]) and not verdict.supported:
                    field_result.problems.append(
                        f"validator rejected {item.name}: {verdict.reason}")
                elif not _is_missing(entry["value"]) and \
                        verdict.confidence < config.thresholds.validation_min_confidence:
                    field_result.problems.append(
                        f"validator confidence {verdict.confidence:.2f} for "
                        f"{item.name} is below the threshold "
                        f"{config.thresholds.validation_min_confidence:.2f}")
            if _is_missing(entry["value"]):
                field_result.status = "missing" if item.required else "accepted"
            elif field_result.problems:
                field_result.status = "rejected"
            else:
                field_result.status = "accepted"

        blocking = [f"{name}: {'; '.join(item.problems)}"
                    for name, item in result.fields.items() if item.problems]
        if blocking:
            result.reasons.extend(blocking)
        else:
            result.status = "finalize"
        return result

    # batch

    def run(self, documents: list[DocumentInput]) -> WorkflowResult:
        """Run one or more documents through the workflow.

        Accepted extractions from every document enter conflict
        resolution together, so the same field stated differently by
        two documents resolves by configured authority or escalates.
        The result reports per-stage model call counts, so the cost
        of every enabled stage is visible and every disabled stage
        shows zero.
        """
        audit: list[AuditEntry] = []
        calls: dict[str, int] = {stage.value: 0 for stage in Stage}
        results = [self._process_document(document, audit, calls)
                   for document in documents]

        resolved: dict[str, Any] = {}
        conflicts: list[str] = []
        batch_id = ",".join(doc.doc_id for doc in documents)
        if self.config.stages.conflict_resolution:
            candidates: list[FieldCandidate] = []
            for result in results:
                document_class = self.config.document_class(result.document_class)
                if document_class is None:
                    continue
                authority = (document_class.authority
                             if self.config.resolver.authority_policy == "class"
                             else 1)
                for item in result.fields.values():
                    if item.status != "accepted" or item.value is None:
                        continue
                    candidates.append(FieldCandidate(
                        field=item.name, value=item.value, doc_id=result.doc_id,
                        document_class=document_class.name, authority=authority,
                        quote=item.evidence.quote, page=item.evidence.page,
                        confidence=item.confidence))
            resolved, conflicts = self.resolver.resolve(candidates)
            self._audit(audit, Stage.CONFLICT_RESOLUTION, batch_id,
                        "conflict" if conflicts else "resolved",
                        provider="deterministic",
                        model=self.config.resolver.mode,
                        input_hash=_hash_text(batch_id),
                        output_summary=f"{len(resolved)} fields, "
                                       f"{len(conflicts)} conflicts")
        else:
            self._skip(audit, Stage.CONFLICT_RESOLUTION, batch_id)

        reasons: list[str] = []
        for result in results:
            reasons.extend(f"{result.doc_id}: {reason}" for reason in result.reasons)
        if conflicts:
            reasons.append(
                f"unresolved conflicts need human review: {', '.join(conflicts)}")
        return WorkflowResult(
            workflow=self.config.name,
            status="finalize" if not reasons else "human_review",
            reasons=reasons,
            documents=results,
            resolved_fields=resolved,
            conflicts=conflicts,
            stages_enabled=[stage.value
                            for stage in self.config.stages.enabled_stages()],
            stages_skipped=[stage.value
                            for stage in self.config.stages.disabled_stages()],
            model_calls=calls,
            audit=audit,
        )

    def run_one(self, document: DocumentInput) -> WorkflowResult:
        return self.run([document])
