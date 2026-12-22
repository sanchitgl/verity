"""Configure Verity from the Python API, in five steps.

    python examples/python_api_example.py            # local Ollama
    python examples/python_api_example.py openai     # needs OPENAI_API_KEY
    python examples/python_api_example.py anthropic  # needs ANTHROPIC_API_KEY
    python examples/python_api_example.py fake       # offline scripted rules

Step 1: define what to extract, one contract per document type.
Step 2: register document types with classifier descriptions.
Step 3: pick a model per stage.
Step 4: toggle stages. A stage that is off makes zero model calls.
Step 5: build the workflow and run documents through it.
"""
from __future__ import annotations

import sys
import tomllib
from datetime import date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import Field

from verity import Contract, DocumentType, Model, Stages, Workflow, load_document

HERE = Path(__file__).resolve().parent
DATA = HERE / "dependent_verification" / "data"


# Step 1: contracts. Required fields are plain types.
# Optional[...] = None means not required. Evidence is automatic:
# the framework wraps every field with a verbatim quote, a page,
# and a confidence, so contracts declare values only.
class BirthCertificate(Contract):
    child_name: str
    date_of_birth: date
    mother_name: str
    father_name: str
    certificate_number: Optional[str] = Field(
        default=None, description="Printed certificate number if present")
    registrar_signature_present: bool


class MarriageCertificate(Contract):
    spouse_one: str
    spouse_two: str
    marriage_date: date
    officiant_signature_present: bool


class TaxForm(Contract):
    taxpayer_name: str
    tax_year: int
    filing_status: str
    dependent_name: Optional[str] = None


class Passport(Contract):
    holder_name: str
    date_of_birth: date
    passport_number: str
    expiry_date: date


# Step 2: document types. The description is written for the
# classifier. Authority ranks the type in conflict resolution.
CLASSES = [
    DocumentType(
        "birth_certificate",
        "A government record of a birth naming the child, the date "
        "of birth, and both parents.",
        BirthCertificate, authority=2),
    DocumentType(
        "marriage_certificate",
        "A government record of a marriage naming both spouses and "
        "the date of marriage.",
        MarriageCertificate, authority=2),
    DocumentType(
        "tax_form",
        "A tax filing naming the taxpayer, the tax year, and the "
        "filing status.",
        TaxForm, authority=2),
    DocumentType(
        "passport",
        "A passport identity page naming the holder, the date of "
        "birth, the passport number, and the expiry date.",
        Passport, authority=3),
    DocumentType(
        "other",
        "Anything that is none of the above, for example a utility bill.",
        authority=0),
]


def stage_models(choice: str) -> dict:
    """Step 3: one model per stage. Stages are independent, so
    classification can run locally while extraction uses a hosted
    model, or all three can use the same model."""
    if choice == "openai":
        model = Model("gpt-4o")
        return {"classification": model, "extraction": model,
                "validation": model}
    if choice == "anthropic":
        model = Model("claude-sonnet-4-5")
        return {"classification": model, "extraction": model,
                "validation": model}
    if choice == "fake":
        # Offline scripted rules from the example config, so this
        # example runs with no model at all.
        config_path = HERE / "dependent_verification" / "workflow.toml"
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        return {
            stage: Model("fake", rules=raw["models"][stage]["rules"])
            for stage in ("classification", "extraction", "validation")
        }
    model = Model("ollama/llama3.2:1b")
    return {"classification": model, "extraction": model,
            "validation": model}


def main() -> int:
    choice = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    if choice not in ("ollama", "openai", "anthropic", "fake"):
        print(__doc__)
        return 2

    # Step 4 and 5: toggle stages, build, and run.
    workflow = Workflow(
        name="dependent_verification",
        classes=CLASSES,
        stages=Stages(orientation=False),
        **stage_models(choice),
    )
    names = ["birth_certificate", "marriage_certificate", "tax_form",
             "passport", "utility_bill"]
    documents = [load_document(DATA / f"{name}.txt") for name in names]
    result = workflow.run(documents)

    print(f"models: {choice}")
    print(f"status: {result.status}")
    print(f"model calls by stage: {result.model_calls}")
    for doc in result.documents:
        print(f"  {doc.doc_id}: class={doc.document_class} status={doc.status}")
        for name, item in doc.fields.items():
            supported = item.validation.supported if item.validation else None
            print(f"    {name} = {item.value!r} "
                  f"(evidence page {item.evidence.page}, "
                  f"verbatim={item.evidence.verbatim}, "
                  f"validation={supported})")
    print(f"conflicts: {result.conflicts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
