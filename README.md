# Verity

Reliability-first document intelligence you configure, not code.

Verity turns a document workflow into one TOML config file: which
document classes exist, which fields to extract from each, which
model runs each stage, and which stages run at all. In return you
get JSON where every value carries its evidence, every check that
ran is recorded, and anything uncertain routes to a human with
reasons instead of silently becoming a wrong answer.

The core idea is reliability, enforced in layers, cheapest and
most deterministic first:

1. **Config is validated before anything runs.** Unknown keys,
   out-of-range thresholds, impossible stage combinations, and
   enabled stages with no model fail at load time with the
   offending path named.
2. **Every stage input and output is a Pydantic model.** The
   extraction schema is generated from your config: each field is
   a strictly typed value wrapped with a verbatim quote, a page,
   and a confidence. A string where an integer belongs, a date
   that is not a date, or a missing quote fails validation with
   the exact field path. Structured errors go back to the model
   for exactly one repair retry; after that, human review.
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
audit as skipped by config. The result reports per-stage model
call counts, so the cost of every enabled stage is visible.
Dependencies are enforced at config load: validation needs
extraction, extraction needs classification or a fixed class.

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

You configure fields; evidence is automatic. Every extracted
value arrives with a verbatim quote, a page, and a confidence,
because the generated schema requires it.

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
python examples/dependent_verification/run_demo.py
```

The demo runs fully offline with a scripted fake provider: five
synthetic documents (birth certificate, marriage certificate, tax
form, passport, utility bill) through one batch, then a gold-set
eval where a certified copy plants a wrong marriage year for the
validation stage to catch. Switching to a real model is a config
edit, documented at the top of the example workflow file.

Command line:

```bash
verity validate-config examples/dependent_verification/workflow.toml
verity run examples/dependent_verification/workflow.toml path/to/document.txt
verity eval examples/dependent_verification/workflow.toml examples/dependent_verification/data
```

In Python:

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

- [Configuration reference](docs/CONFIGURATION.md): every config
  section, stage toggles, providers, thresholds, and rules.
- [Architecture](docs/ARCHITECTURE.md): how the layers fit, where
  reliability is enforced, and what is deliberately not built.

## Status

Version 0.1.0. The deterministic resolver ships; reasoning and
hybrid resolver modes are reserved config names that fail loudly
until they exist. List fields with per-item evidence and a parser
plugin example are next. The name is a working name.
