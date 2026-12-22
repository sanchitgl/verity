"""Dependent verification workflow, configured step by step.

``build_workflow`` follows the five builder steps: set a model
for each stage, add document classes for classification, add
extraction fields to each class, set stage toggles, then
validate. The fake choice runs scripted rules from
``fake_rules.py`` so the demo and the gold-set eval need no model
and no keys. Real choices swap every stage model in step 1.
"""
from __future__ import annotations

import sys
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pydantic import Field

from fake_rules import FAKE_RULES
from verity import Contract, Model, Workflow


class BirthCertificate(Contract):
    child_name: str = Field(
        description="Full name of the child whose birth is recorded.")
    date_of_birth: date = Field(description="The child's date of birth.")
    mother_name: str = Field(
        description="Full name of the mother as recorded on the certificate.")
    father_name: Optional[str] = Field(
        default=None,
        description="Full name of the father as recorded on the certificate.")
    certificate_number: Optional[str] = Field(
        default=None,
        description="The certificate number printed on the document.")
    registrar_signature_present: bool = Field(
        description="Whether a registrar signature or seal is present.")


class MarriageCertificate(Contract):
    spouse_one: str = Field(description="Full name of the first spouse.")
    spouse_two: str = Field(description="Full name of the second spouse.")
    marriage_date: date = Field(
        description="The date the marriage took place.")
    officiant_signature_present: bool = Field(
        description="Whether an officiant signature is present.")


class FilingStatus(str, Enum):
    SINGLE = "single"
    JOINT = "married filing jointly"
    SEPARATE = "married filing separately"
    HEAD = "head of household"


class TaxForm(Contract):
    taxpayer_name: str = Field(
        description="Full name of the primary taxpayer.")
    tax_year: int = Field(description="The tax year the form covers.")
    filing_status: FilingStatus = Field(
        description="The filing status claimed on the form.")
    dependent_name: Optional[str] = Field(
        default=None,
        description="Name of a dependent claimed on the form.")


class Passport(Contract):
    holder_name: str = Field(description="Full name of the passport holder.")
    date_of_birth: date = Field(description="The holder's date of birth.")
    passport_number: str = Field(
        pattern=r"^[A-Z0-9]+$", description="The passport number.")
    expiry_date: date = Field(description="The date the passport expires.")


def stage_models(choice: str = "fake") -> dict:
    """One model per stage. Stages are independent: a cheap model
    can classify, a strong model can extract, and a different model
    or a decision service can validate."""
    if choice == "fake":
        return {stage: Model("fake", rules=rules)
                for stage, rules in FAKE_RULES.items()}
    if choice == "openai":
        model = Model("gpt-4o")
    elif choice == "anthropic":
        model = Model("claude-sonnet-4-5")
    elif choice == "ollama":
        model = Model("ollama/llama3.2:1b")
    else:
        raise ValueError(
            f"unknown model choice {choice!r}; use fake, ollama, "
            "openai, or anthropic")
    return {"classification": model, "extraction": model,
            "validation": model}


def build_workflow(choice: str = "fake") -> Workflow:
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
        description="A government record of a birth. It names the "
                    "child, the date and place of birth, and the "
                    "parents, and usually carries a certificate "
                    "number and a registrar signature or seal.",
        authority=2)
    workflow.add_document_class(
        "marriage_certificate",
        description="A government record of a marriage. It names "
                    "both spouses, the date and place of marriage, "
                    "and usually carries an officiant or registrar "
                    "signature.",
        authority=2)
    workflow.add_document_class(
        "tax_form",
        description="An income tax return or tax statement. It "
                    "names the taxpayer, the tax year, the filing "
                    "status, and any dependents claimed.",
        authority=2)
    workflow.add_document_class(
        "passport",
        description="A passport identity page. It names the holder, "
                    "gives the date of birth, a passport number, "
                    "and an expiry date.",
        authority=3)
    workflow.add_document_class(
        "other",
        description="Any document that is not one of the identity "
                    "or tax documents above, for example a utility "
                    "bill, a bank statement, or a letter.",
        authority=0)

    # Step 3: extraction. Add fields to each document class.
    # Evidence is automatic: every field must arrive with a
    # verbatim quote, a page, and a confidence.
    workflow.add_fields("birth_certificate", BirthCertificate)
    workflow.add_fields("marriage_certificate", MarriageCertificate)
    workflow.add_fields("tax_form", TaxForm)
    workflow.add_fields("passport", Passport)
    workflow.add_rule("passport", "date_of_birth", "expiry_date",
                      description="A passport expires after the "
                                  "holder is born.")
    # The "other" class gets no fields, so nothing is extracted
    # from documents that land there.

    # Step 4: stages and options, each section separately.
    # Orientation is off, so it makes zero model calls.
    workflow.set_stages(orientation=False)

    # Step 5: validate. Errors name the missing step.
    workflow.validate()
    return workflow
