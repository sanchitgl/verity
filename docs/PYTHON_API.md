# Python API

The Python API is the primary interface. You declare extraction
fields as a Pydantic contract class, bind contracts to document
types, pick a model per stage, and toggle stages in code. The
result is the same validated `WorkflowConfig` a TOML file
produces, running the identical pipeline. Use code while
developing; use a [config file](CONFIGURATION.md) when operations
needs to change models, thresholds, or toggles without a deploy.

```python
from datetime import date

from verity import Contract, DocumentType, Model, Stages, Workflow, load_document


class MarriageCertificate(Contract):
    spouse_one: str
    spouse_two: str
    marriage_date: date


workflow = Workflow(
    name="dependent_verification",
    classes=[
        DocumentType(
            "marriage_certificate",
            "A government record of a marriage. It names both "
            "spouses and the date of marriage.",
            MarriageCertificate,
            authority=2,
        ),
        DocumentType("other", "Anything else.", authority=0),
    ],
    classification=Model("ollama/llama3.2:1b"),
    extraction=Model("gpt-4o"),
    validation=Model("claude-sonnet-4-5"),
    stages=Stages(orientation=False),
)

result = workflow.run([load_document("certificate.txt")])
print(result.status)        # "finalize" or "human_review"
print(result.model_calls)   # calls per stage; disabled stages are 0
print(result.to_dict())     # full JSON: fields, evidence, audit
```

Evidence is automatic. The contract declares values only; at
extraction time the framework requires a verbatim quote, a page,
and a confidence for every field, checks the quote against the
page text, and has the validation stage decide whether the quote
supports the value.

## Contracts

A `Contract` subclass declares the fields of one document type.

```python
from enum import Enum
from typing import Optional

from pydantic import Field

from verity import Contract


class FilingStatus(str, Enum):
    SINGLE = "single"
    JOINT = "married filing jointly"


class Dependent(Contract):
    name: str
    age: Optional[int] = None


class TaxForm(Contract):
    taxpayer_name: str = Field(description="The taxpayer full name.")
    tax_year: int
    filing_status: FilingStatus
    dependents: list[Dependent]
    aliases: list[str] = Field(default_factory=list)
    preparer: Optional[str] = None
    reference: str = Field(pattern=r"^TF-\d+$")
```

Supported field types:

- `str`, `int`, `float`, `bool`, and `date`, strictly typed at
  extraction. A boolean cannot pose as an integer and a string
  cannot pose as a number.
- String-valued `Enum` subclasses. The model must return one of
  the values.
- `list` of any scalar type or enum, and `list` of a nested
  `Contract` for repeating objects such as dependents or line
  items. The evidence quote wraps the whole list and must support
  every item; per-item evidence is not claimed.

Required and optional:

- A plain typed field is required. When the model cannot find it,
  it must return null and the document routes to human review.
- `Optional[...]` or `... | None` with a `None` default is
  optional. A field with any default is optional.
- An empty list counts as not found, the same as null or blank
  text.

Metadata:

- `Field(description=...)` becomes the field meaning in the
  extraction and validation prompts. Write it for the model.
- `Field(pattern=...)` is enforced on string values and on string
  list items by the generated schema.
- Other Pydantic constraints, such as `Field(ge=0)`, are rejected
  at workflow construction with the field named. A constraint the
  pipeline does not enforce would be a false reliability claim, so
  it fails loudly instead of being silently dropped.

Field names must be lowercase snake_case, matching the config
schema both interfaces share.

## Document types

`DocumentType(name, description, contract, authority=...)` binds
a contract to a class the classifier can assign.

- `name` is the label in results and audit entries.
- `description` is written for the classifier prompt: what this
  document is, what it contains, and how it differs from the
  other classes.
- `contract` is optional. A type with no contract extracts
  nothing, which fits an `other` catch-all class.
- `authority` ranks the type in cross-document conflict
  resolution. A passport can outrank a worksheet; equal-rank
  disagreement escalates to a human in any arrival order.
- `rules` accepts deterministic cross-field rules, for example a
  birth date that must precede an expiry date.

`DocumentClassSpec` is an alias for `DocumentType`.
`DocumentClass` remains the validated config model both
interfaces produce.

## Models

`Model(...)` picks one stage model and returns a `ModelConfig`.
Stage arguments accept `Model(...)`, a shorthand string, a dict,
or a `ModelConfig` directly. `default_model=` sets the model
every stage inherits unless it has its own.

Shorthands:

| Shorthand | Endpoint | Key | Temperature |
|---|---|---|---|
| `ollama/<model>` | `http://localhost:11434/v1` | none | 0.0 |
| `gpt...`, `o1`/`o3`/`o4` style | `https://api.openai.com/v1` | `OPENAI_API_KEY` | 0.0 |
| `claude...` | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` | not sent |
| `fake` | scripted offline provider | none | n/a |

Claude runs through the Anthropic OpenAI-compatible endpoint.
No temperature is sent because newer Claude models reject one
below their default through that endpoint. Prompt caching is not
available through the compatibility layer.

Every `ModelConfig` field can be overridden by keyword:
`base_url`, `api_key_env`, `temperature`, `provider`,
`structured_output`, `timeout_seconds`, `endpoint_url`,
`interface`, and `rules`. With no name, keywords alone define the
model, which is how decision endpoints and custom providers are
configured in code:

```python
validation=Model(provider="decision_http",
                 endpoint_url="https://decisions.example.com/validate")
```

An unknown shorthand raises instead of guessing an endpoint. For
any other OpenAI-compatible server, pass the model name with
explicit `base_url` and `api_key_env`:

```python
extraction=Model("my-model",
                 base_url="https://gateway.example.com/v1",
                 api_key_env="GATEWAY_KEY")
```

Keys are read from the environment variable named by
`api_key_env` and never live in code or config.

The fake provider runs scripted responses offline, for demos,
tests, and evals:

```python
classification=Model("fake", rules=[
    {"matches": ["You classify documents", "TAX FORM"],
     "response": {"document_class": "tax_form", "confidence": 0.95,
                  "rationale": "tax form heading"}},
])
```

A rule fires when every string in `matches` appears in the
prompt. A string `response` is returned verbatim, which makes
malformed output scriptable for repair tests.

## Stages and options

`Stages(...)` toggles each stage. Defaults run the full pipeline
except orientation, which is opt-in for scanned pages. A disabled
stage makes zero model calls, needs no model, and is audited as
skipped. Dependencies are enforced at construction: validation
needs extraction, and extraction needs classification or
`fixed_class=`.

```python
workflow = Workflow(
    classes=[...],
    extraction=Model("gpt-4o"),
    stages=Stages(classification=False, validation=False),
    fixed_class="tax_form",
)
```

Further keyword options mirror the config file:

- `thresholds=`: a `ThresholdConfig` or dict of confidence
  thresholds and the unknown-class policy.
- `evidence=`: an `EvidenceConfig` or dict, for example
  `{"require_verbatim": False}` when page text is unavailable.
- `resolver_config=`: a `ResolverConfig` or dict. Passing a
  resolver object as `resolver=` overrides conflict resolution in
  code instead.
- `providers=`: provider objects by stage name, for tests or
  custom transports.

Passing both a `WorkflowConfig` and keyword construction is an
error. The two paths are alternatives, not layers.

## Inspecting the built workflow

`workflow.config` is the validated `WorkflowConfig`, identical in
shape to what a TOML file loads. Serialize it with
`workflow.config.model_dump(mode="json")` to see exactly what
will run, or to hand operations a starting point for a config
file.
