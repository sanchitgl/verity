# Verity

Reliability-first document intelligence, code first.

Declare extraction fields as a Pydantic contract, bind contracts
to document types, pick a model per stage, and toggle each stage.
In return you get JSON where every value carries its evidence,
every check that ran is recorded, and anything uncertain routes
to a human with reasons instead of silently becoming a wrong
answer. A TOML config file is the deployment layer over the same
validated workflow, for operations teams that change models or
toggles without a deploy.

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

You declare values; evidence is automatic. Every extracted value
arrives with a verbatim quote, a page, and a confidence, because
the generated schema requires it. Contracts support scalars,
string enums, optional fields, and lists of scalars or nested
contracts. `Model(...)` shorthands cover Ollama, OpenAI, and
Claude, with explicit endpoint overrides for anything else
OpenAI-compatible. See the [Python API reference](docs/PYTHON_API.md).

The core idea is reliability, enforced in layers, cheapest and
most deterministic first:

1. **The workflow is validated before anything runs.** Unknown
   keys, out-of-range thresholds, impossible stage combinations,
   and enabled stages with no model fail at construction with the
   offending path named, in code and in config alike.
2. **Every stage input and output is a Pydantic model.** The
   extraction schema is generated from your contract: each field
   is a strictly typed value wrapped with a verbatim quote, a
   page, and a confidence. A string where an integer belongs, a
   date that is not a date, or a missing quote fails validation
   with the exact field path. Structured errors go back to the
   model for exactly one repair retry; after that, human review.
3. **Deterministic verification before model opinion.** The quote
   must appear verbatim on the cited page, required fields must be
   present, and configured cross-field rules must hold. No model
   verdict can override a failed deterministic check.
4. **Independent validation.** A separate model, or a decision
   service, checks whether the evidence actually supports each
   value, with its own confidence threshold.
5. **Conflicts escalate, never silently overwrite.** The same
   field stated differently by two documents resolves by
   configured class authority or goes to a human. Arrival order
   never decides.
6. **Abstention is a feature.** Low confidence at any stage,
   unknown class, missing evidence, validator rejection: all
   route to human review with reasons. The pipeline reports; it
   does not guess, and it never fails open.

## Stages, each one a toggle

| Stage | What it does | Model call |
|---|---|---|
| `orientation` | Detect page rotation (0/90/180/270) and record the correction | decision endpoint or chat model, per page or per document |
| `classification` | Assign the document to a configured class | chat model or decision endpoint |
| `extraction` | Extract per-class fields, each with evidence | chat model |
| `evidence_verification` | Verbatim quote, required, cross-field checks | none, deterministic |
| `validation` | Does the evidence support the value | chat model or decision endpoint |
| `conflict_resolution` | Resolve disagreements across documents | none, deterministic |

A disabled stage makes zero model calls and is recorded in the
audit as skipped. The result reports per-stage model call counts,
so the cost of every enabled stage is visible. Dependencies are
enforced at construction: validation needs extraction, extraction
needs classification or a fixed class. In code that is
`stages=Stages(orientation=False, validation=False)`. The same
workflow as a config file, the deployment layer:

```toml
[stages]
orientation = false        # scanned pages only; off means zero calls
classification = true
extraction = true
evidence_verification = true
validation = true
conflict_resolution = true

[models.classification]
provider = "openai_compatible"
model = "gpt-4o-mini"
api_key_env = "OPENAI_API_KEY"

[models.extraction]
provider = "openai_compatible"
model = "gpt-4o"
api_key_env = "OPENAI_API_KEY"

[models.validation]
provider = "decision_http"
endpoint_url = "https://decisions.example.com/validate"

[[classes]]
name = "marriage_certificate"
description = "A government record of a marriage. It names both spouses, the date and place of marriage, and usually carries an officiant signature."
authority = 2

[[classes.fields]]
name = "marriage_date"
type = "date"
description = "The date the marriage took place."
```

Any OpenAI-compatible endpoint works for chat stages, including
local servers, by changing `base_url` and `model`. Decision
stages post JSON to your endpoint and expect a label and
confidence back, which fits a TypeScript service or a decision
API. Keys are read from the environment variable named by
`api_key_env` and never live in the config.

## Quickstart

Python 3.11 or newer. The one core dependency is Pydantic v2.

```bash
pip install -e .
python examples/python_api_example.py fake
python examples/dependent_verification/run_demo.py
```

The Python API example walks through configuring a workflow in
code in five steps: contracts, document types, a model per stage,
stage toggles, then run. Pass `ollama`, `openai`, or `anthropic`
instead of `fake` to run it against a real model.

The demo runs fully offline with a scripted fake provider: five
synthetic documents (birth certificate, marriage certificate, tax
form, passport, utility bill) through one batch, then a gold-set
eval where a certified copy plants a wrong marriage year for the
validation stage to catch. Switching to a real model is a config
edit, documented at the top of the example workflow file, or a
`Model(...)` change in code.

Command line:

```bash
verity validate-config examples/dependent_verification/workflow.toml
verity run examples/dependent_verification/workflow.toml path/to/document.txt
verity eval examples/dependent_verification/workflow.toml examples/dependent_verification/data
```

The same workflow from a config file, in Python:

```python
from verity import Workflow, load_document

workflow = Workflow.from_toml("workflow.toml")
result = workflow.run([load_document("certificate.txt")])
print(result.status)          # "finalize" or "human_review"
print(result.model_calls)     # calls per stage; disabled stages are 0
print(result.to_dict())       # full JSON: fields, evidence, audit
```

## Input boundary

Verity consumes pages of text. Parsing and OCR stay outside: plug
in your parser of choice and hand over a `DocumentInput`, or load
plain text files directly. A PDF path without a parser plugin
raises with the reason instead of being silently treated as text.
Pages may carry image references and rotation metadata for the
orientation stage.

## Documentation

- [Python API reference](docs/PYTHON_API.md): contracts, document
  types, model shorthand, stage toggles, and options.
- [Configuration reference](docs/CONFIGURATION.md): every config
  section, stage toggles, providers, thresholds, and rules.
- [Architecture](docs/ARCHITECTURE.md): how the layers fit, where
  reliability is enforced, and what is deliberately not built.

## Status

Version 0.1.0. The deterministic resolver ships; reasoning and
hybrid resolver modes are reserved names that fail loudly until
they exist. List fields ship with whole-list evidence; per-item
evidence and a parser plugin example are next. The name is a
working name.
