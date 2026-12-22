# Configuration reference

One TOML file describes a complete workflow. It is validated by
Pydantic at load: unknown keys are rejected, thresholds must be
between 0 and 1, stage dependencies are checked, and every enabled
model stage must have a model. Errors name the offending path, for
example `thresholds.classification_min_confidence: Input should be
less than or equal to 1`.

The same structures exist as Python models (`WorkflowConfig` and
friends), so a workflow can be built in code and serialized with
`model_dump(mode="json")`.

## `[workflow]`

```toml
[workflow]
name = "dependent_verification"
fixed_class = ""   # optional; required when classification is off and extraction is on
```

## `[stages]`

Every stage is individually toggleable. A disabled stage makes
zero model calls, needs no model configured, and appears in the
audit as skipped by config.

```toml
[stages]
orientation = false
classification = true
extraction = true
evidence_verification = true
validation = true
conflict_resolution = true
```

Defaults are shown above: everything on except orientation, which
is opt-in because it only matters for scanned pages.

Dependencies, enforced at config load:

- `extraction` needs `classification` enabled or
  `workflow.fixed_class` set, so the workflow knows which fields
  to extract.
- `evidence_verification`, `validation`, and
  `conflict_resolution` each need `extraction`.
- `orientation` and `classification` stand alone. A
  classification-only workflow is valid: turn extraction and its
  dependents off.

Turning a stage off trades reliability for cost, explicitly.
Disabling `validation` removes the semantic evidence check but
keeps deterministic verification. Disabling
`evidence_verification` removes the verbatim quote check, the
required-field check, and cross-field rules; schema type checks
still run, because they are part of extraction itself.

## `[models.<stage>]`

One model per model stage: `orientation`, `classification`,
`extraction`, `validation`. A `[models.default]` entry is
inherited by stages with no entry of their own. Only enabled
stages need a model.

```toml
[models.extraction]
provider = "openai_compatible"
model = "gpt-4o"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
temperature = 0.0
timeout_seconds = 60.0
structured_output = "json_schema"
```

Providers:

- `openai_compatible`: chat completions over HTTP. Covers OpenAI,
  compatible gateways, and local servers such as Ollama or vLLM
  through `base_url`. `structured_output` is `json_schema`
  (default), `json_object`, or `prompt_only` for endpoints without
  structured output support. The generated Pydantic schema is sent
  as the response schema in `json_schema` mode, and output is
  validated locally regardless of mode.
- `decision_http`: posts JSON to `endpoint_url` and expects
  `{"label": ..., "confidence": ...}` back, with optional
  `supported` and `reason`. Fits orientation, classification, and
  validation, for example a TypeScript service or a decision API.
  Extraction cannot use it; decision services cannot extract
  fields and evidence.
- `fake`: scripted responses for offline demos, tests, and evals.
  Rules fire when every string in `matches` appears in the prompt
  or decision payload. A string `response` is returned verbatim,
  which makes malformed output scriptable for repair tests.

`interface` is `auto` (default), `chat`, or `decision`. It selects
which shape a stage uses when a provider implements both, which
matters for the fake provider and for custom providers.

Custom providers register in code and become valid config names:

```python
from verity import register_provider
register_provider("my_gateway", lambda config: MyProvider(config))
```

Keys are read from the environment variable named by
`api_key_env`. A literal key in the config is never read.

## `[[classes]]` and `[[classes.fields]]`

```toml
[[classes]]
name = "passport"
description = "A passport identity page. It names the holder, gives the date of birth, a passport number, and an expiry date."
authority = 3

[[classes.fields]]
name = "passport_number"
type = "string"
description = "The passport number."
pattern = "^[A-Z0-9]+$"

[[classes.fields]]
name = "expiry_date"
type = "date"
description = "The date the passport expires."
required = true
```

- `description` is written for the classifier and extractor
  prompts: what the document is, what it contains, how it differs
  from the other classes.
- `authority` ranks the class in conflict resolution. Higher
  wins; equal-rank disagreement escalates.
- Field `type` is `string`, `number`, `integer`, `boolean`,
  `date`, or `enum`. `enum` requires `values`; `values` on a
  string field also restricts it to the listed options.
- `pattern` is a regular expression the value must match, checked
  in the generated schema.
- `required = false` makes a field optional. Required fields that
  come back null route to human review; the schema allows null
  even for required fields, because forcing a value would reward
  invention.

Evidence is not configured. Every field in the generated schema
is a nested model of value, verbatim quote, page, and confidence.

Cross-field rules are deterministic and checked in the evidence
verification stage:

```toml
[[classes.rules]]
kind = "date_before"
field = "date_of_birth"
other = "expiry_date"
description = "A passport expires after the holder is born."
```

## `[evidence]`

```toml
[evidence]
require_verbatim = true
```

When true, a quote whose cited page text is unavailable is a
problem, not a pass. When false, unverifiable evidence is noted
as `verbatim: null` and does not block.

## `[thresholds]`

Below a threshold the workflow abstains to human review with the
reason recorded.

```toml
[thresholds]
orientation_min_confidence = 0.7
classification_min_confidence = 0.7
field_min_confidence = 0.6
validation_min_confidence = 0.7
review_unknown_class = true
```

## `[resolver]`

```toml
[resolver]
mode = "deterministic"
authority_policy = "class"
```

`authority_policy` is `class` (rank by document class authority)
or `manual` (every document ranks equally, so any disagreement
escalates). `mode` values `reasoning` and `hybrid` are reserved
for a model-assisted resolver and fail at load until that exists,
rather than silently running the deterministic one.

## Result shape

`Workflow.run` returns a `WorkflowResult` Pydantic model.
`result.to_dict()` is JSON with:

- `status`: `finalize` or `human_review`, with `reasons`.
- `documents`: per-document class, orientation decisions, fields
  with value, evidence (quote, page, verbatim), confidence,
  validation verdict, problems, and status.
- `resolved_fields` and `conflicts`: cross-document resolution,
  with sources, corroboration counts, superseded values, and
  contenders on conflict.
- `stages_enabled`, `stages_skipped`, and `model_calls`: per-stage
  call counts, zero for disabled stages.
- `audit`: one entry per model call, deterministic check, and
  skipped stage, with provider, model, prompt version, input
  hash, latency, attempt, and decision.
