"""Configure Verity step by step with the Python API.

    python examples/python_api_example.py            # local Ollama
    python examples/python_api_example.py openai     # needs OPENAI_API_KEY
    python examples/python_api_example.py anthropic  # needs ANTHROPIC_API_KEY
    python examples/python_api_example.py fake       # offline scripted rules

The five steps:

1. Set a model for each stage, separately.
2. Add document classes for classification, one at a time.
3. Add extraction fields to each document class.
4. Set stages and options, each section separately.
5. Validate, then run.
"""
from __future__ import annotations

import sys
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent
                       / "dependent_verification"))

from pydantic import Field

from verity import Contract, Model, Workflow, load_document

HERE = Path(__file__).resolve().parent
DATA = HERE / "dependent_verification" / "data"


# Contracts declare extraction fields for step 3. Required fields
# are plain types. Optional[...] = None means not required.
# Evidence is automatic: the framework wraps every field with a
# verbatim quote, a page, and a confidence, so contracts declare
# values only.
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


class FilingStatus(str, Enum):
    SINGLE = "single"
    JOINT = "married filing jointly"
    SEPARATE = "married filing separately"
    HEAD = "head of household"


class Passport(Contract):
    holder_name: str
    date_of_birth: date
    passport_number: str
    expiry_date: date


def stage_models(choice: str) -> dict:
    """Model choice for step 1. Stages are independent, so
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
        # Offline scripted rules in Python, so this example runs
        # with no model at all.
        from fake_rules import FAKE_RULES
        return {stage: Model("fake", rules=rules)
                for stage, rules in FAKE_RULES.items()}
    model = Model("ollama/llama3.2:1b")
    return {"classification": model, "extraction": model,
            "validation": model}


def build_workflow(choice: str) -> Workflow:
    workflow = Workflow("dependent_verification")

    # Step 1: models, one per stage, each set separately.
    models = stage_models(choice)
    workflow.set_model("classification", models["classification"])
    workflow.set_model("extraction", models["extraction"])
    workflow.set_model("validation", models["validation"])

    # Step 2: classification. Add document classes one at a time.
    # The description is written for the classifier. Authority
    # ranks the class in cross-document conflict resolution.
    workflow.add_document_class(
        "birth_certificate",
        description="A government record of a birth naming the "
                    "child, the date of birth, and both parents.",
        authority=2)
    workflow.add_document_class(
        "marriage_certificate",
        description="A government record of a marriage naming both "
                    "spouses and the date of marriage.",
        authority=2)
    workflow.add_document_class(
        "tax_form",
        description="A tax filing naming the taxpayer, the tax "
                    "year, and the filing status.",
        authority=2)
    workflow.add_document_class(
        "passport",
        description="A passport identity page naming the holder, "
                    "the date of birth, the passport number, and "
                    "the expiry date.",
        authority=3)
    workflow.add_document_class(
        "other",
        description="Anything that is none of the above, for "
                    "example a utility bill.",
        authority=0)

    # Step 3: extraction. Add fields to each document class.
    # Contract classes work, and so do inline field types.
    workflow.add_fields("birth_certificate", BirthCertificate)
    workflow.add_fields("marriage_certificate", MarriageCertificate)
    workflow.add_fields(
        "tax_form",
        taxpayer_name=(str, Field(description="The taxpayer full name.")),
        tax_year=int,
        filing_status=FilingStatus,
        dependent_name=Optional[str])
    workflow.add_fields("passport", Passport)
    workflow.add_rule("passport", "date_of_birth", "expiry_date")
    # The "other" class gets no fields, so nothing is extracted
    # from documents that land there.

    # Step 4: stages and options, each section separately.
    # A stage that is off makes zero model calls.
    workflow.set_stages(orientation=False)
    workflow.set_thresholds(classification=0.7, extraction=0.6)
    workflow.set_evidence(require_verbatim=True)

    # Step 5: validate. Errors name the missing step.
    workflow.validate()
    return workflow


def main() -> int:
    choice = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    if choice not in ("ollama", "openai", "anthropic", "fake"):
        print(__doc__)
        return 2

    workflow = build_workflow(choice)
    print(workflow.summary())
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
