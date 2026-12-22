# Architecture

Verity is a reliability layer for document intelligence. Models do
the reading; the framework decides what may be believed, what must
be checked, and what goes to a human. Every decision around that
boundary is deterministic, validated, and audited.

## Pipeline

```text
contracts in code, or config (TOML), validated into WorkflowConfig
                                  |
document (pages of text)          v
  -> orientation      (toggle, decision or chat model)
  -> classification   (toggle, chat model or decision endpoint)
  -> extraction       (toggle, chat model, generated Pydantic schema)
  -> evidence verification (toggle, deterministic, no model)
  -> validation       (toggle, chat model or decision endpoint)
  -> conflict resolution   (toggle, deterministic, across documents)
  -> WorkflowResult   (finalize or human_review, with audit)
```

Each stage is individually toggleable, in code or in config. A disabled stage
makes zero model calls and is audited as skipped by config, so
cost control and reliability control are the same switch, pulled
deliberately. Stage dependencies are validated when the config
loads, not discovered mid-batch.

## Where reliability is enforced

**Construction boundary.** Contracts in code and the TOML file
both become the same Pydantic models with
unknown keys forbidden. Thresholds are range-checked, field types
and patterns are checked, stage combinations that cannot work are
rejected, and an enabled model stage with no model is an error.
Nothing runs on a config that merely looks plausible.

**Generated extraction schemas.** For each document class, the
configured fields generate a Pydantic model in which every field
is a nested evidence model: strictly typed value, verbatim quote,
page, confidence. Strict scalar types mean a boolean cannot pose
as an integer and a number cannot pose as a string. Dates must be
dates, enum values must be in the configured set, patterns must
match, extra keys are forbidden. Values are nullable even when
required, so a model that cannot find a field says null and the
deterministic layer routes to review, instead of the schema
pressuring it to invent.

**Repair, once.** When model output fails schema validation, the
structured field-level errors go back to the model for exactly one
repair retry. A second failure routes the document to human
review with the errors attached. There is no retry loop quietly
burning calls, and no partial acceptance of malformed output.

**Deterministic before semantic.** Evidence verification runs
without a model: the quote must appear verbatim on the cited
page, required fields must be present, cross-field rules must
hold. Only then does the validation model judge whether the
evidence supports the value. A fabricated quote fails before any
model is asked its opinion, and no model opinion can override a
deterministic failure.

**Abstention thresholds.** Orientation, classification,
extraction, and validation each carry a confidence threshold.
Below it, the workflow abstains to human review with the reason
recorded. Unknown document class does the same by default.

**Conflict resolution.** Accepted extractions from a batch resolve
together. Highest configured class authority wins, agreement
counts as corroboration, lower-ranked differing values are
recorded as superseded, and equal-authority disagreement
escalates with both contenders attached. Arrival order never
decides. The resolver sits behind a small protocol so a richer
revision ledger can plug in later without changing the workflow.

**Audit and cost.** Every model call, deterministic check, and
skipped stage is an audit entry with provider, model, prompt
version, input hash, latency, attempt, and decision. The result
reports per-stage model call counts. If a stage ran, you can see
what it cost and what it decided; if it did not run, you can see
that too.

## Model shapes

Chat stages use a `complete` protocol; decision stages use a
`decide` protocol returning a label and confidence, the shape a
TypeScript service or decision API exposes. Orientation,
classification, and validation accept either shape. Extraction
requires chat, because fields and evidence do not fit a label.
Providers are per stage, so a cheap classifier, a strong
extractor, and an independent validator are three config blocks.
Built in providers are an OpenAI-compatible HTTP client, a
decision HTTP client, and a scripted fake for offline work.
Custom providers register by name.

Prompts put stable instructions, class descriptions, and field
definitions first and the document last, so provider prompt
caching can reuse the prefix across a batch.

## Deliberately not built

- **OCR and parsing.** Input is pages of text through a parser
  plugin protocol. A PDF without a parser raises instead of being
  treated as text.
- **A vector store or retrieval layer.** Documents are read whole
  per stage. Long-document retrieval is a plugin concern.
- **Keyword authority.** Authority ranks come from config, per
  document class. Keyword cues overfit the documents they were
  written for and cannot see negation; they are not the product.
- **A reasoning resolver.** The config names are reserved and
  fail loudly until the resolver exists and is measured.
- **List fields.** Fields are single-valued in 0.1.0. Per-item
  evidence for lists, such as multiple dependents, is next.

## Evaluation

The gold-set harness runs a workflow over labeled cases and
reports classification accuracy, field accuracy, evidence
verbatim rate, validation catch rate on planted errors, and
escalation rate. The shipped example plants a wrong marriage year
so the catch rate is measured, not assumed. Run the same dataset
after every config or prompt change; a metric moving the wrong
way is a regression.
