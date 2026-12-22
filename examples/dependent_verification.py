"""Dependent verification with Verity.

    pip install -e .
    python examples/dependent_verification.py

Uses a local Ollama model. Swap any model string for a hosted
one, for example "gpt-4o" or "claude-sonnet-4-5", and set the
matching API key.
"""
from datetime import date
from pathlib import Path
from typing import Optional

from pydantic import Field

from verity import Contract, Model, Workflow, load_document

DATA = Path(__file__).parent / "dependent_verification" / "data"


# 1. Extraction fields, one contract per document class.
#    Field(description=...) goes into the extraction prompt.
class BirthCertificate(Contract):
    child_name: str = Field(
        description="The child's full legal name as printed")
    date_of_birth: date
    mother_name: str
    father_name: str
    certificate_number: Optional[str] = Field(
        default=None, description="Printed certificate number if present")
    registrar_signature_present: bool


class MarriageCertificate(Contract):
    spouse_one: str
    spouse_two: str
    marriage_date: date = Field(
        description="The date the marriage took place, not the "
                    "date the certificate was issued")
    officiant_signature_present: bool


class TaxForm(Contract):
    taxpayer_name: str
    tax_year: int
    filing_status: str = Field(
        description="Filing status exactly as printed, for example "
                    "married filing jointly")
    dependent_name: Optional[str] = None


class Passport(Contract):
    holder_name: str
    date_of_birth: date
    passport_number: str
    expiry_date: date


# 2. Create the workflow, set a model for each stage.
workflow = Workflow("dependent_verification")
workflow.set_model("classification", Model("ollama/llama3.2:1b"))
workflow.set_model("extraction", Model("ollama/llama3.2:1b"))
workflow.set_model("validation", Model("ollama/llama3.2:1b"))

# 3. Document classes. Descriptions go into the classifier prompt.
workflow.add_document_class(
    "birth_certificate",
    description="A government record of a birth naming the child, "
                "the date of birth, and both parents.")
workflow.add_document_class(
    "marriage_certificate",
    description="A government record of a marriage naming both "
                "spouses and the date of marriage.")
workflow.add_document_class(
    "tax_form",
    description="A tax filing naming the taxpayer, the tax year, "
                "and the filing status.")
workflow.add_document_class(
    "passport",
    description="A passport identity page naming the holder, the "
                "date of birth, the passport number, and the "
                "expiry date.")
workflow.add_document_class(
    "other",
    description="Anything that is none of the above, for example "
                "a utility bill.")

# 4. Extraction fields for each class. "other" extracts nothing.
workflow.add_fields("birth_certificate", BirthCertificate)
workflow.add_fields("marriage_certificate", MarriageCertificate)
workflow.add_fields("tax_form", TaxForm)
workflow.add_fields("passport", Passport)
workflow.add_rule("passport", "date_of_birth", "expiry_date")

# 5. Stages. Orientation is off: these documents are upright.
workflow.set_stages(orientation=False)

# 6. Validate, load documents, run, print.
workflow.validate()

documents = [
    load_document(DATA / "birth_certificate.txt"),
    load_document(DATA / "marriage_certificate.txt"),
    load_document(DATA / "tax_form.txt"),
    load_document(DATA / "passport.txt"),
    load_document(DATA / "utility_bill.txt"),
]
result = workflow.run(documents)

print(result.status)        # "finalize" or "human_review"
print(result.model_calls)   # calls per stage; disabled stages are 0
for doc in result.documents:
    print(doc.doc_id, doc.document_class, doc.status)
    for name, item in doc.fields.items():
        print(" ", name, "=", item.value,
              "| evidence:", item.evidence.quote)
for reason in result.reasons:
    print("human review:", reason)
