"""Model providers: one small protocol per model shape.

Chat stages talk to a provider with a ``complete`` method.
Decision stages talk to a provider with a ``decide`` method that
returns a label and a confidence, which is the shape a TypeScript
service or a decision API naturally exposes. Orientation,
classification, and validation can run on either shape; extraction
needs a chat provider. A provider may implement both.

Built in providers use only the standard library plus Pydantic.
The OpenAI-compatible provider speaks the chat completions API, so
the same Model(...) declaration reaches OpenAI, a compatible gateway, or a
local server such as Ollama or vLLM by changing ``base_url`` and
``model``. The fake provider runs scripted responses offline and
records every call by stage, which is how the tests prove a
disabled stage makes zero calls.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ._spec import WorkflowError, _ModelSpec, custom_provider_factory


class ProviderError(RuntimeError):
    """A model call failed. The workflow routes to human review."""


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    content: str
    page_images: tuple[tuple[int, bytes], ...] = Field(default=(), exclude=True, repr=False)

    def chat_payload(self) -> dict[str, Any]:
        if not self.page_images:
            return self.model_dump()
        parts: list[dict[str, Any]] = [{"type": "text", "text": self.content}]
        for number, jpeg in self.page_images:
            encoded = base64.b64encode(jpeg).decode("ascii")
            parts.append({"type": "text", "text": f"[page {number}]"})
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + encoded}})
        return {"role": self.role, "content": parts}


class ProviderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    usage: dict[str, Any] = Field(default_factory=dict)


class DecisionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    supported: bool | None = None
    reason: str = ""
    model: str = ""
    provider: str = ""
    latency_ms: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class ChatProvider(Protocol):
    def complete(self, messages: list[Message],
                 response_schema: Mapping[str, Any] | None = None,
                 stage: str = "") -> ProviderResponse:
        ...


@runtime_checkable
class DecisionProvider(Protocol):
    def decide(self, payload: Mapping[str, Any], stage: str = "") -> DecisionResult:
        ...


# Transport seam for tests: (url, headers, body bytes, timeout) -> parsed JSON.
Transport = Callable[[str, Mapping[str, str], bytes, float], Mapping[str, Any]]


def _urllib_transport(url: str, headers: Mapping[str, str], body: bytes,
                      timeout: float) -> Mapping[str, Any]:
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers=dict(headers))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderError(f"model endpoint returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"model endpoint unreachable: {exc}") from exc
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            f"model endpoint returned non-JSON output: {payload[:200]!r}") from exc
    if not isinstance(parsed, dict):
        raise ProviderError("model endpoint returned JSON that is not an object")
    return parsed


def _api_key(spec: _ModelSpec) -> str:
    if not spec.api_key_env:
        return ""
    key = os.environ.get(spec.api_key_env, "")
    if not key:
        raise WorkflowError(
            f"environment variable {spec.api_key_env} named by api_key_env "
            "is not set; export the key there instead of putting it in code")
    return key


# Keywords strict structured-output endpoints disagree on. OpenAI
# requires every property in ``required``; Anthropic rejects numeric
# and length limits. The constraints still matter, so they move into
# the description for the model and stay enforced locally by
# Pydantic validation of the reply.
_LOCAL_ONLY_CONSTRAINTS = (
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "minLength", "maxLength", "minItems", "maxItems",
    "minProperties", "maxProperties", "format",
)


def strict_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JSON schema for strict endpoints.

    Every object lists all of its properties as required with
    ``additionalProperties`` false, defaults are dropped, and
    constraints strict endpoints reject are described in words
    instead. Optional meaning is preserved by nullable types in
    the generated schemas, and every removed constraint is still
    checked locally when the reply is validated.
    """
    result: dict[str, Any] = {}
    notes: list[str] = []
    for key, value in schema.items():
        if key == "default":
            continue
        if key in _LOCAL_ONLY_CONSTRAINTS:
            notes.append(f"{key}={value}")
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, Mapping):
            # A map of names to schemas, not a schema itself. Recurse
            # into each named schema so a field named like a keyword
            # survives.
            result[key] = {
                name: strict_json_schema(sub) if isinstance(sub, Mapping) else sub
                for name, sub in value.items()
            }
        elif isinstance(value, Mapping):
            result[key] = strict_json_schema(value)
        elif isinstance(value, list):
            result[key] = [
                strict_json_schema(item) if isinstance(item, Mapping) else item
                for item in value
            ]
        else:
            result[key] = value
    properties = result.get("properties")
    if isinstance(properties, Mapping):
        result["required"] = list(properties)
        result["additionalProperties"] = False
    if notes:
        note = "Constraints checked locally: " + ", ".join(notes) + "."
        existing = str(result.get("description", "")).strip()
        result["description"] = f"{existing} {note}".strip()
    return result


class OpenAICompatibleProvider:
    """Chat completions over HTTP, standard library only."""

    supports_vision = True

    def __init__(self, spec: _ModelSpec, transport: Transport | None = None):
        self._spec = spec
        self.transport = transport or _urllib_transport

    def complete(self, messages: list[Message],
                 response_schema: Mapping[str, Any] | None = None,
                 stage: str = "") -> ProviderResponse:
        spec = self._spec
        body: dict[str, Any] = {
            "model": spec.model,
            "messages": [message.chat_payload() for message in messages],
        }
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        if response_schema is not None:
            if spec.structured_output == "json_schema":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": f"{stage or 'result'}_result",
                                    "schema": strict_json_schema(response_schema),
                                    "strict": True},
                }
            elif spec.structured_output == "json_object":
                body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        key = _api_key(spec)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = spec.base_url.rstrip("/") + "/chat/completions"
        started = time.perf_counter()
        parsed = self.transport(url, headers, json.dumps(body).encode("utf-8"),
                                spec.timeout_seconds)
        latency = (time.perf_counter() - started) * 1000
        try:
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"unexpected chat completions response shape: {str(parsed)[:300]}") from exc
        if isinstance(content, list):  # content parts from some gateways
            content = "".join(str(part.get("text", "")) for part in content
                              if isinstance(part, Mapping))
        return ProviderResponse(
            text=str(content),
            model=str(parsed.get("model", spec.model)),
            provider="openai_compatible",
            latency_ms=latency,
            usage=parsed.get("usage", {}) if isinstance(parsed.get("usage"), Mapping) else {},
        )


class DecisionHttpProvider:
    """A decision endpoint: POST JSON, expect a label and confidence.

    Request body: ``{"stage": ..., "task": ..., "input": {...}}``.
    Expected response: ``{"label": ..., "confidence": ...}`` with
    optional ``supported`` and ``reason`` for validation calls, and
    a rotation label such as ``"90"`` for orientation calls.
    """

    def __init__(self, spec: _ModelSpec, transport: Transport | None = None):
        self._spec = spec
        self.transport = transport or _urllib_transport

    def decide(self, payload: Mapping[str, Any], stage: str = "") -> DecisionResult:
        spec = self._spec
        headers = {"Content-Type": "application/json"}
        key = _api_key(spec)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        started = time.perf_counter()
        parsed = self.transport(spec.endpoint_url, headers,
                                json.dumps(dict(payload)).encode("utf-8"),
                                spec.timeout_seconds)
        latency = (time.perf_counter() - started) * 1000
        label = parsed.get("label", parsed.get("decision", ""))
        if isinstance(label, (int, float)) and not isinstance(label, bool):
            label = str(int(label)) if float(label).is_integer() else str(label)
        if not isinstance(label, str) or not label:
            raise ProviderError(
                f"decision endpoint response needs a string 'label': {str(parsed)[:300]}")
        confidence = parsed.get("confidence", 0.0)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ProviderError("decision endpoint 'confidence' must be a number")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ProviderError(
                f"decision endpoint 'confidence' must be from 0 to 1, got {confidence}")
        supported = parsed.get("supported")
        return DecisionResult(
            label=label,
            confidence=float(confidence),
            supported=bool(supported) if isinstance(supported, bool) else None,
            reason=str(parsed.get("reason", "")),
            model=spec.model or spec.endpoint_url,
            provider="decision_http",
            latency_ms=latency,
            raw=dict(parsed),
        )


class JevProvider:
    """TypeSafe Jev, the decision model, spoken natively.

    Jev is not a chat model. It takes a state plus typed questions
    and returns probabilities: a ``choice`` question picks one of
    named options, a ``noul`` question returns the probability
    that the answer is yes. This provider translates Verity
    decision payloads into that shape:

    - classification: one choice question, options are the
      document classes with their descriptions as criteria, plus
      ``unknown``. State is the document text, truncated to
      ``MAX_STATE_CHARS`` characters.
    - validation: one noul question per field, asking whether the
      evidence quote supports the extracted value. A document's
      fields go in a single Jev call through ``decide_many``.
    - orientation: one choice question over the four rotations.

    Extraction is not offered. Jev does not generate text, so the
    extraction stage needs a chat model; ``validate()`` rejects
    Jev there before anything runs.
    """

    MAX_STATE_CHARS = 60_000
    DEFAULT_ENDPOINT = "https://api.typesafe.ai/v1/systemone"

    def __init__(self, spec: _ModelSpec, transport: Transport | None = None):
        self._spec = spec
        self.transport = transport or _urllib_transport

    @property
    def endpoint(self) -> str:
        spec = self._spec
        if spec.endpoint_url:
            return spec.endpoint_url
        base = (spec.base_url or "").rstrip("/")
        if base and "api.openai.com" not in base:
            return base if base.endswith("/systemone") else base + "/systemone"
        return self.DEFAULT_ENDPOINT

    def decide(self, payload: Mapping[str, Any], stage: str = "") -> DecisionResult:
        task = str(payload.get("task", ""))
        data = payload.get("input", {})
        if not isinstance(data, Mapping):
            raise ProviderError(f"jev payload input must be an object, got {data!r}")
        if task == "document_classification":
            return self._classify(data)
        if task == "evidence_support":
            return self.decide_many([payload], stage=stage)[0]
        if task == "orientation_detection":
            return self._orient(data)
        raise ProviderError(
            f"jev cannot run task {task or stage!r}; Jev is a decision "
            "model for classification, validation, and orientation. "
            "Extraction needs a chat model such as Model('gpt-4o').")

    def decide_many(self, payloads: list[Mapping[str, Any]],
                    stage: str = "") -> list[DecisionResult]:
        """All validation fields for one document in one Jev call."""
        fields = []
        questions: dict[str, Any] = {}
        for payload in payloads:
            data = payload.get("input", {})
            if not isinstance(data, Mapping) or \
                    payload.get("task") != "evidence_support":
                return [self.decide(item, stage=stage) for item in payloads]
            field = str(data.get("field", ""))
            fields.append(field)
            questions[field] = {
                "type": "noul",
                "instructions": (
                    f"Does the evidence quote support that the field "
                    f"{field!r} has the value {data.get('value')!r}? "
                    f"Field meaning: {data.get('meaning') or 'not given'}. "
                    f"Evidence quote from page {data.get('page')}: "
                    f"{data.get('evidence_quote', '')!r}. Answer yes only "
                    "if the quote directly supports that exact value."),
            }
        state = {"fields": [
            {"field": item["input"].get("field"),
             "meaning": item["input"].get("meaning", ""),
             "value": item["input"].get("value"),
             "evidence_quote": item["input"].get("evidence_quote", ""),
             "page": item["input"].get("page")}
            for item in payloads]}
        answers, parsed, latency = self._call(state, questions)
        results = []
        for field in fields:
            noul = self._noul(answers, field)
            supported = noul >= 0.5
            results.append(DecisionResult(
                label="supported" if supported else "unsupported",
                confidence=noul if supported else 1.0 - noul,
                supported=supported,
                reason=f"Jev probability the evidence supports the "
                       f"value: {noul:.2f}",
                model=str(parsed.get("model", self._spec.model)),
                provider="jev", latency_ms=latency, raw=dict(parsed)))
        return results

    def _classify(self, data: Mapping[str, Any]) -> DecisionResult:
        classes = data.get("classes", [])
        criteria: dict[str, Any] = {}
        for item in classes:
            if isinstance(item, Mapping) and item.get("name"):
                criteria[str(item["name"])] = item.get("description") or None
        if not criteria:
            raise ProviderError("jev classification payload has no classes")
        criteria.setdefault(
            "unknown", "None of the other document classes fits this document.")
        questions = {"document_class": {
            "type": "choice",
            "instructions": (
                "Which document class is this document? Judge by what "
                "the document is, not by which class is closest. "
                "Choose unknown when none of the classes fits."),
            "criteria": criteria,
        }}
        text = str(data.get("text", ""))[: self.MAX_STATE_CHARS]
        answers, parsed, latency = self._call(text, questions)
        label, confidence = self._choice(answers, "document_class", criteria)
        return DecisionResult(
            label=label, confidence=confidence,
            reason=f"Jev chose {label} at {confidence:.2f}",
            model=str(parsed.get("model", self._spec.model)),
            provider="jev", latency_ms=latency, raw=dict(parsed))

    def _orient(self, data: Mapping[str, Any]) -> DecisionResult:
        criteria = {
            "0": "Upright, reads normally, no rotation.",
            "90": "Rotated 90 degrees clockwise from upright.",
            "180": "Upside down, rotated 180 degrees from upright.",
            "270": "Rotated 270 degrees clockwise from upright.",
        }
        questions = {"rotation": {
            "type": "choice",
            "instructions": (
                "How far clockwise is this page rotated from upright? "
                "Judge from the text direction and layout. When the "
                "page reads normally, choose 0."),
            "criteria": criteria,
        }}
        text = str(data.get("text", ""))[: self.MAX_STATE_CHARS]
        answers, parsed, latency = self._call(text, questions)
        label, confidence = self._choice(answers, "rotation", criteria)
        return DecisionResult(
            label=label, confidence=confidence,
            reason=f"Jev chose rotation {label} at {confidence:.2f}",
            model=str(parsed.get("model", self._spec.model)),
            provider="jev", latency_ms=latency, raw=dict(parsed))

    def _call(self, state: Any, questions: Mapping[str, Any]):
        spec = self._spec
        headers = {"Content-Type": "application/json"}
        key = _api_key(spec)  # raises naming TYPESAFE_API_KEY when unset
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {"model": spec.model, "state": state,
                "questions": dict(questions)}
        started = time.perf_counter()
        parsed = self.transport(self.endpoint, headers,
                                json.dumps(body, default=str).encode("utf-8"),
                                spec.timeout_seconds)
        latency = (time.perf_counter() - started) * 1000
        answers = parsed.get("answers")
        if not isinstance(answers, Mapping):
            raise ProviderError(
                f"jev response needs an 'answers' object: {str(parsed)[:300]}")
        return answers, parsed, latency

    @staticmethod
    def _answer(answers: Mapping[str, Any], question_id: str) -> Mapping[str, Any]:
        answer = answers.get(question_id)
        if not isinstance(answer, Mapping):
            raise ProviderError(
                f"jev response is missing an answer for {question_id!r}: "
                f"{str(dict(answers))[:300]}")
        return answer

    @classmethod
    def _choice(cls, answers: Mapping[str, Any], question_id: str,
                criteria: Mapping[str, Any]) -> tuple[str, float]:
        answer = cls._answer(answers, question_id)
        label = answer.get("choice")
        if not isinstance(label, str) or label not in criteria:
            raise ProviderError(
                f"jev choice answer must be one of {', '.join(criteria)}, "
                f"got {label!r}")
        confidence = answer.get("confidence")
        if not isinstance(confidence, (int, float)) or \
                isinstance(confidence, bool):
            probabilities = answer.get("probabilities")
            confidence = probabilities.get(label) \
                if isinstance(probabilities, Mapping) else None
        if not isinstance(confidence, (int, float)) or \
                isinstance(confidence, bool) or \
                not 0.0 <= float(confidence) <= 1.0:
            raise ProviderError(
                f"jev choice confidence must be from 0 to 1, got {confidence!r}")
        return label, float(confidence)

    @classmethod
    def _noul(cls, answers: Mapping[str, Any], question_id: str) -> float:
        answer = cls._answer(answers, question_id)
        noul = answer.get("noul")
        if not isinstance(noul, (int, float)) or isinstance(noul, bool) or \
                not 0.0 <= float(noul) <= 1.0:
            raise ProviderError(
                f"jev noul answer for {question_id!r} must be a probability "
                f"from 0 to 1, got {noul!r}")
        return float(noul)


class FakeProvider:
    """Scripted responses for offline demos, tests, and evals.

    Scripted rules are tried in order; a rule fires when all
    of its match strings appear in the prompt or payload. A queue of
    one-shot responses can be supplied in code for repair tests.
    Every call is recorded on ``calls`` with its stage, so tests can
    assert that a disabled stage was never called.
    """

    supports_vision = True

    def __init__(self, spec: _ModelSpec | None = None,
                 queue: list[Any] | None = None):
        self._spec = spec or _ModelSpec(provider="fake", model="fake")
        self.queue = list(queue or [])
        self.calls: list[dict[str, Any]] = []

    def calls_for(self, stage: str) -> int:
        return sum(1 for call in self.calls if call["stage"] == stage)

    def _next(self, haystack: str) -> Any:
        if self.queue:
            return self.queue.pop(0)
        for rule in self._spec.rules:
            if all(match in haystack for match in rule.matches):
                return rule.response
        raise ProviderError(
            "fake provider has no scripted response for this prompt; "
            f"prompt starts with: {haystack[:160]!r}")

    def complete(self, messages: list[Message],
                 response_schema: Mapping[str, Any] | None = None,
                 stage: str = "") -> ProviderResponse:
        haystack = "\n".join(message.content for message in messages)
        self.calls.append({"kind": "complete", "stage": stage,
                           "messages": [m.model_dump() for m in messages]})
        response = self._next(haystack)
        text = response if isinstance(response, str) else json.dumps(response)
        return ProviderResponse(text=text, model=self._spec.model or "fake",
                                provider="fake", latency_ms=0.0)

    def decide(self, payload: Mapping[str, Any], stage: str = "") -> DecisionResult:
        haystack = json.dumps(dict(payload), sort_keys=True, default=str)
        self.calls.append({"kind": "decide", "stage": stage,
                           "payload": dict(payload)})
        response = self._next(haystack)
        if not isinstance(response, Mapping):
            raise ProviderError("fake decision response must be an object")
        label = response.get("label", "")
        if isinstance(label, (int, float)) and not isinstance(label, bool):
            label = str(int(label))
        return DecisionResult(
            label=str(label),
            confidence=float(response.get("confidence", 0.0)),
            supported=response.get("supported")
            if isinstance(response.get("supported"), bool) else None,
            reason=str(response.get("reason", "")),
            model=self._spec.model or "fake",
            provider="fake",
            raw=dict(response),
        )


def build_provider(spec: _ModelSpec) -> Any:
    """Instantiate the provider a stage model spec names."""
    factory = custom_provider_factory(spec.provider)
    if factory is not None:
        return factory(spec)
    if spec.provider == "openai_compatible":
        return OpenAICompatibleProvider(spec)
    if spec.provider == "decision_http":
        return DecisionHttpProvider(spec)
    if spec.provider == "jev":
        return JevProvider(spec)
    return FakeProvider(spec)
