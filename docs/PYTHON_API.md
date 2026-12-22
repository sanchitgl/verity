# Python API

Configuration is step by step in code. Each section is set
separately, inspected separately, and validated together at the
end, with errors naming the missing step. There is no config
file. For a complete workflow in one file, run
`python examples/dependent_verification.py`. It uses a local
Ollama model by default; change the model strings in the file
to use a hosted model instead.

```python
from datetime import date

from verity import Contract, Model, Workflow, load_document


class MarriageCertificate(Contract):
    spouse_one: str
    spouse_two: str
    marriage_date: date


workflow = Workflow("dependent_verification")

# Step 1: models, one per stage, each set separately.
workflow.set_model("classification", Model("ollama/llama3.2:1b"))
workflow.set_model("extraction", Model("gpt-4o"))
workflow.set_model("validation", Model("claude-sonnet-4-5"))

# Step 2: classification. Add document classes one at a time.
workflow.add_document_class(
    "marriage_certificate",
    description="A government record of a marriage. It names both "
                "spouses and the date of marriage.")
workflow.add_document_class(
    "other", description="Anything else.")

# Step 3: extraction. Add fields to each document class.
workflow.add_fields("marriage_certificate", MarriageCertificate)

# Step 4: stages and options, each section separately.
workflow.set_stages(orientation=False)

# Step 5: validate and run. Errors name the missing step.
workflow.validate()
result = workflow.run([load_document("certificate.txt")])
print(result.status)        # "finalize" or "human_review"
print(result.model_calls)   # calls per stage; disabled stages are 0
print(result.to_dict())     # full JSON: fields, evidence, audit
```

Every setter returns the workflow, so calls can chain. Setup
state is inspectable at any point: `workflow.models`,
`workflow.document_classes` with each class and its field names,
`workflow.stages`, `workflow.thresholds`, `workflow.is_ready`,
and `workflow.summary()` for one line of progress per step.
Changing any section after `validate()` marks the workflow not
ready again. `run()` validates first either way, so calling
`validate()` directly is optional and useful for failing fast at
startup.

Evidence is automatic. Contracts and inline fields declare
values only; at extraction time the framework requires a
verbatim quote, a page, and a confidence for every field, checks
the quote against the page text, and has the validation stage
decide whether the quote supports the value.

## Step 1: models, one per stage

`set_model(stage, model)` sets one stage at a time. Stages that
take a model are `orientation`, `classification`, `extraction`,
and `validation`. Evidence verification is deterministic and
takes no model. `set_models(...)` sets
several at once, and `set_default_model(model)` sets the model
every stage inherits unless it has its own. Pass `None` to clear
a stage model. A shorthand string works anywhere `Model(...)`
does.

`Model(...)` shorthands:

| Shorthand | Endpoint | Key | Temperature |
|---|---|---|---|
| `ollama/<model>` | `http://localhost:11434/v1` | none | 0.0 |
| `gpt...`, `o1`/`o3`/`o4` style | `https://api.openai.com/v1` | `OPENAI_API_KEY` | 0.0 |
| `claude...` | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` | not sent |
| `jev...` | `https://api.typesafe.ai/v1/systemone` | `TYPESAFE_API_KEY` | n/a, decision model |
| `fake` | scripted offline provider | none | n/a |

Jev is TypeSafe's decision model, covered below. Claude runs
through the Anthropic OpenAI-compatible endpoint.
No temperature is sent because newer Claude models reject one
below their default through that endpoint. Prompt caching is not
available through the compatibility layer.

Every model setting can be overridden by keyword: `base_url`,
`api_key_env`, `temperature`, `provider`, `structured_output`,
`timeout_seconds`, `endpoint_url`, `interface`, and `rules`.
With no name, keywords alone define the model, which is how
decision endpoints and custom providers are declared in code:

```python
workflow.set_model(
    "validation",
    Model(provider="decision_http",
          endpoint_url="https://decisions.example.com/validate"))
```


### Jev, the TypeSafe decision model

Jev is not a chat model. It takes a state plus typed questions
and returns probabilities, which fits the decision stages
directly. Name it like any other model:

```python
workflow.set_model("classification", Model("jev-1.16.0"))
workflow.set_model("extraction", Model("gpt-4o"))
workflow.set_model("validation", Model("jev-1.16.0"))
```

The key comes from `TYPESAFE_API_KEY`. Classification becomes
one Jev choice question, with your document classes and their
descriptions as the options, plus `unknown`. Validation becomes
one yes or no probability question per field, asking whether
the evidence quote supports the extracted value, and every
field of a document goes in a single Jev call. Orientation is a
choice over the four rotations. Document text sent as state is
truncated at 60,000 characters.

Extraction still needs a chat model. Jev does not generate
text, so `validate()` rejects Jev for extraction and names the
fix. Keep Jev for classification, validation, and orientation,
where a calibrated probability is exactly what the stage
needs.

An unknown shorthand raises instead of guessing an endpoint. For
any other OpenAI-compatible server, pass the model name with
explicit `base_url` and `api_key_env`:

```python
workflow.set_model(
    "extraction",
    Model("my-model", base_url="https://gateway.example.com/v1",
          api_key_env="GATEWAY_KEY"))
```

Keys are read from the environment variable named by
`api_key_env` and never live in code.

The fake provider runs scripted responses offline, for demos,
tests, and evals:

```python
workflow.set_model("classification", Model("fake", rules=[
    {"matches": ["You classify documents", "TAX FORM"],
     "response": {"document_class": "tax_form", "confidence": 0.95,
                  "rationale": "tax form heading"}},
]))
```

A rule fires when every string in `matches` appears in the
prompt. A string `response` is returned verbatim, which makes
malformed output scriptable for repair tests.

## Step 2: document classes for classification

`add_document_class(name, description=...)` adds one class at
a time.

- `name` is the label in results and audit entries. Lowercase
  snake_case.
- `description` is written for the classifier prompt: what this
  document is, what it contains, and how it differs from the
  other classes.

Adding the same class twice is an error. A class with no fields
added in step 3 extracts nothing, which fits an `other`
catch-all class.

## Step 3: extraction fields per document class

`add_fields(class_name, ...)` adds fields to one class. Two
ways, mixable across calls.

A contract class, best when fields repeat or nest:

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


workflow.add_fields("tax_form", TaxForm)
```

Inline field types, best for short field lists:

```python
workflow.add_fields(
    "tax_form",
    taxpayer_name=(str, Field(description="The taxpayer full name.")),
    tax_year=int,
    filing_status=FilingStatus,
    dependent_name=Optional[str])
```

`add_field(class_name, field_name, field_type, description=...,
required=..., pattern=...)` adds one field at a time. Adding
fields to a class that was not added in step 2 is an error
naming the missing call, and adding the same field twice is an
error.

Supported field types:

- `str`, `int`, `float`, `bool`, and `date`, strictly typed at
  extraction. A boolean cannot pose as an integer and a string
  cannot pose as a number.
- String-valued `Enum` subclasses. The model must return one of
  the values.
- `list` of any scalar type or enum, and `list` of a nested
  `Contract` for repeating objects such as dependents or line
  items. The evidence quote wraps the whole list and must
  support every item; per-item evidence is not claimed.

Required and optional:

- A plain typed field is required. When the model cannot find
  it, it must return null and the document routes to human
  review.
- `Optional[...]` or `... | None` with a `None` default is
  optional. A field with any default is optional.
- An empty list counts as not found, the same as null or blank
  text.

Metadata:

- `Field(description=...)` becomes the field meaning in the
  extraction and validation prompts. Write it for the model.
- `Field(pattern=...)` is enforced on string values and on
  string list items by the generated schema.
- Other Pydantic constraints, such as `Field(ge=0)`, are
  rejected when the fields are added, with the field named. A
  constraint the pipeline does not enforce would be a false
  reliability claim, so it fails loudly instead of being
  silently dropped.

Field names must be lowercase snake_case.

Cross-field rules are deterministic checks spanning two fields,
added per class:

```python
workflow.add_rule("passport", "date_of_birth", "expiry_date",
                  description="A passport expires after the "
                              "holder is born.")
```

## Step 4: stages and options

Each section has its own setter.

`set_stages(...)` toggles stages. Defaults run the full pipeline
except orientation, which is opt-in for scanned pages. A
disabled stage makes zero model calls, needs no model, and is
audited as skipped.

```python
workflow.set_stages(orientation=False, validation=False)
```

`set_thresholds(...)` sets confidence thresholds. Short names
map to the real fields: `classification`, `extraction` or
`field`, `validation`, and `orientation`. Full names such as
`classification_min_confidence` and `review_unknown_class` also
work. Below a threshold the workflow abstains to human review
instead of guessing.

```python
workflow.set_thresholds(classification=0.7, extraction=0.6)
```

`set_evidence(require_verbatim=True)` is the default: the quote
must appear on the cited page. Set it to False only when page
text is unavailable to check against.

`set_fixed_class("tax_form")` with
`set_stages(classification=False)` skips classification when
every document is already known to be one class.

Dependencies are enforced at validation: validation needs
extraction, and extraction needs classification or a fixed
class.

## Step 5: validate and run

`validate()` checks every step and reports all problems
together, each naming its step and the exact fixing call:

```text
Workflow setup is incomplete:
- Step 1 incomplete: no model set for extraction. Call
  workflow.set_model('extraction', Model(...)), set a default
  with workflow.set_default_model(Model(...)), or disable the
  stage with workflow.set_stages(extraction=False).
- Step 2 incomplete: no document classes added. Call
  workflow.add_document_class('marriage_certificate',
  description='...') for each class the classifier
  should assign.
```

`run(documents)` validates first, then runs the batch.
`run_one(document)` is the single-document form.

## One-shot constructor, convenience only

The earlier one-shot form still works and validates immediately:

```python
workflow = Workflow(
    name="dependent_verification",
    classes=[DocumentType("marriage_certificate", "...",
                          MarriageCertificate)],
    classification=Model("ollama/llama3.2:1b"),
    extraction=Model("gpt-4o"),
    validation=Model("claude-sonnet-4-5"),
    stages=Stages(orientation=False),
)
```

The step-by-step builder is the primary path. The one-shot form
exists so existing code keeps working; new code should configure
each section separately.

## Evaluation

`run_evals(workflow, dataset_dir)` runs a gold-set dataset, a
folder with a `cases.json` manifest and the documents it names,
and reports classification accuracy, field accuracy, evidence
verbatim rate, validation catch rate on planted errors, and
escalation rate. It takes the workflow object directly, so it
runs in a test suite or CI after any model or prompt change.
