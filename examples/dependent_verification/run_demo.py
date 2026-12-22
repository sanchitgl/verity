"""Dependent verification demo, fully offline.

Runs five synthetic documents through one workflow in a single
batch, so conflict resolution sees the same facts stated by several
documents: the child's date of birth arrives from both the birth
certificate and the passport and corroborates. Then it runs the
gold-set eval, where a certified copy plants a wrong marriage year
for the validation stage to catch.

    python examples/dependent_verification/run_demo.py

To use a real model, edit workflow.toml and replace a stage block
with an openai_compatible provider, a model name, and api_key_env
naming the environment variable that holds the key. Nothing else
changes. To stop paying for a stage, set it to false under
[stages]; it will make zero model calls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from verity import Workflow, load_document, run_evals

HERE = Path(__file__).resolve().parent


def main() -> int:
    workflow = Workflow.from_toml(str(HERE / "workflow.toml"))
    names = ["birth_certificate", "marriage_certificate", "tax_form",
             "passport", "utility_bill"]
    documents = [load_document(HERE / "data" / f"{name}.txt") for name in names]
    result = workflow.run(documents)
    print(f"workflow: {result.workflow}")
    print(f"status: {result.status}")
    print(f"stages enabled: {', '.join(result.stages_enabled)}")
    print(f"stages skipped: {', '.join(result.stages_skipped)}")
    print(f"model calls by stage: {result.model_calls}")
    for doc in result.documents:
        print(f"  {doc.doc_id}: class={doc.document_class} status={doc.status}")
        for name, item in doc.fields.items():
            supported = item.validation.supported if item.validation else None
            print(f"    {name} = {item.value!r} "
                  f"(evidence page {item.evidence.page}, "
                  f"verbatim={item.evidence.verbatim}, "
                  f"validation={supported})")
    print("resolved fields across documents:")
    print(json.dumps({name: item.model_dump(mode="json")
                      for name, item in result.resolved_fields.items()},
                     indent=2, default=str))
    print(f"conflicts: {result.conflicts}")
    print(f"audit entries: {len(result.audit)}")
    print()
    print("gold-set eval:")
    report = run_evals(workflow, HERE / "data")
    print(report.summary())
    for item in report.results:
        print(f"  {item.case_id}: class={item.predicted_class} status={item.status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
