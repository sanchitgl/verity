# Verity

Reliability-first document intelligence, code first.

Configuration is step by step in code, each section separately:
set a model for each stage, add document classes for
classification, add extraction fields to each class, set stage
toggles and options, then validate and run. In return you get
JSON where every value carries its evidence, every check that
ran is recorded, and anything uncertain routes to a human with
reasons instead of silently becoming a wrong answer. There is
no config file to keep in sync with your code.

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

You declare values; evidence is automatic. Every extracted value
arrives with a verbatim quote, a page, and a confidence, because
the generated schema requires it. Contracts support scalars,
string enums, optional fields, and lists of scalars or nested
contracts. `Model(...)` shorthands cover Ollama, OpenAI, Claude, and
TypeSafe's Jev decision model, with explicit endpoint
overrides for anything else OpenAI-compatible. See the [Python API reference](docs/PYTHON_API.md).

The core idea is reliability, enforced in layers, cheapest and
most deterministic first:

1. **The workflow is validated before anything runs.**
   Out-of-range thresholds, impossible stage combinations, and
   enabled stages with no model fail at ``validate()`` with the
   missing step and the exact fixing call named.
2. **Every stage input and output is a Pydantic model.** The
   extraction schema is generated from your contract: each field
   is a strictly typed value wrapped with a verbatim quote, a
   page, and a confidence. A string where an integer belongs, a
   date that is not a date, or a missing quote fails validation
   with the exact field path. Structured errors go back to the
   model for exactly one repair retry; after that, human review.
3. **Deterministic verification before model opinion.** The quote
   must appear verbatim on the cited page, required fields must be
   present, and declared cross-field rules must hold. No model
   verdict can override a failed deterministic check.
4. **Independent validation.** A separate model, or a decision
   service, checks whether the evidence actually supports each
   value, with its own confidence threshold.
5. **Abstention is a feature.** Low confidence at any stage,
   unknown class, missing evidence, validator rejection: all
   route to human review with reasons. The pipeline reports; it
   does not guess, and it never fails open.

## Stages, each one a toggle

| Stage | What it does | Model call |
|---|---|---|
| `orientation` | Detect page rotation (0/90/180/270) and record the correction | decision endpoint or chat model, per page or per document |
| `classification` | Assign the document to a declared document type | chat model or decision endpoint |
| `extraction` | Extract per-class fields, each with evidence | chat model |
| `evidence_verification` | Verbatim quote, required, cross-field checks | none, deterministic |
| `validation` | Does the evidence support the value | chat model or decision endpoint |

A disabled stage makes zero model calls and is recorded in the
audit as skipped. The result reports per-stage model call counts,
so the cost of every enabled stage is visible. Dependencies are
enforced at validation: validation needs extraction, extraction
needs classification or a fixed class.

Any OpenAI-compatible endpoint works for chat stages, including
local servers, through `Model(...)` overrides such as `base_url`
and `api_key_env`. Decision stages post JSON to your endpoint and
expect a label and confidence back, which fits a TypeScript
service or a decision API:

```python
validation = Model(provider="decision_http",
                   endpoint_url="https://decisions.example.com/validate")
```

TypeSafe's Jev decision model works natively, no endpoint code
needed. It fits classification, validation, and orientation,
where a calibrated probability is what the stage needs.
Extraction still needs a chat model, because Jev does not
generate text:

```python
workflow.set_model("classification", Model("jev-1.16.0"))
workflow.set_model("extraction", Model("gpt-4o"))
workflow.set_model("validation", Model("jev-1.16.0"))
```

The Jev key comes from `TYPESAFE_API_KEY`.

Keys are read from the environment variable named by
`api_key_env` and never live in code.

## Quickstart

Python 3.11 or newer. The one core dependency is Pydantic v2.

```bash
pip install -e .
python examples/dependent_verification.py
```

One example file, `examples/dependent_verification.py`, holds a
complete workflow in reading order: extraction fields per
document class, a model per stage, the document classes, which
fields belong to which class, stage toggles, then validate and
run. Copy it and adapt it.

It runs five synthetic documents (birth certificate, marriage
certificate, tax form, passport, utility bill) against a local
Ollama model by default, so Ollama must be running with
llama3.2:1b pulled. To use hosted models instead, change the
model strings in the example, for example to `gpt-4o` or
`claude-sonnet-4-5`, and set the matching API key. Gold-set
evaluation is a library call,
`run_evals(workflow, dataset_dir)`, so it runs in your test
suite or CI with no extra tooling.

## PDF and vision

Install the optional reader from this checkout with `pip install -e '.[pdf]'`.
The default PDF reader retains page text and renders bounded JPEGs in memory.
Text and Markdown still work without extras. Custom parsers take priority.

```python
workflow.set_vision(classification=True, extraction=True)
result = workflow.run_one(load_document("invoice.pdf"))
```

Use an image-capable chat model for each enabled stage. Page images go to
those configured endpoints only. Image-only extractions need human review
or an OCR text layer for quote verification. See the
[local Ollama example](examples/pdf_vision.py) and [limits](docs/PYTHON_API.md#pdf-input).

## Documentation

- [Python API reference](docs/PYTHON_API.md): the five
  configuration steps, contracts, inline fields, model
  shorthand, stage toggles, and options.
- [Architecture](docs/ARCHITECTURE.md): how the layers fit, where
  reliability is enforced, and what is deliberately not built.

## Status

Version 0.1.0. List fields ship with whole-list evidence;
per-item evidence and a parser plugin example are next. The name
is a working name.
