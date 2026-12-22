"""Dependent verification: a complete Verity workflow in one file.

This is the file to copy and adapt. It is organized the way you
would write your own workflow, in reading order:

1. Extraction fields for each document class.
2. A model for each stage.
3. The document classes the classifier can assign.
4. Which fields belong to which class.
5. Which stages are on.
6. Validate, load documents, run, print.

Install the package first, from the repository root:

    pip install -e .

Then run this file:

    python examples/dependent_verification.py fake
    python examples/dependent_verification.py
    python examples/dependent_verification.py openai
    python examples/dependent_verification.py anthropic

"fake" runs fully offline with scripted answers from the appendix
at the bottom of this file. The default is a local Ollama model.
"openai" needs OPENAI_API_KEY set, "anthropic" needs
ANTHROPIC_API_KEY set.
"""
import sys
from datetime import date
from pathlib import Path
from typing import Optional

from pydantic import Field

from verity import Contract, Model, Workflow, load_document, run_evals

# The sample documents live next to this file, in
# dependent_verification/data/.
DATA = Path(__file__).parent / "dependent_verification" / "data"


# ------------------------------------------------------------------
# 1. Extraction fields, one contract per document class.
#
# A contract lists the fields to extract from that document type.
# A plain type means the field is required. Optional[...] = None
# means the field may be missing. You declare values only: Verity
# automatically requires a verbatim evidence quote, a page number,
# and a confidence for every extracted field.
# ------------------------------------------------------------------

# Fields to extract from a birth certificate.
class BirthCertificate(Contract):
    child_name: str
    date_of_birth: date
    mother_name: str
    father_name: str
    certificate_number: Optional[str] = Field(
        default=None, description="Printed certificate number if present")
    registrar_signature_present: bool


# Fields to extract from a marriage certificate.
class MarriageCertificate(Contract):
    spouse_one: str
    spouse_two: str
    marriage_date: date
    officiant_signature_present: bool


# Fields to extract from a tax form.
class TaxForm(Contract):
    taxpayer_name: str
    tax_year: int
    filing_status: str
    dependent_name: Optional[str] = None


# Fields to extract from a passport.
class Passport(Contract):
    holder_name: str
    date_of_birth: date
    passport_number: str
    expiry_date: date


def build_workflow(choice: str = "fake") -> Workflow:
    """Assemble the workflow. Sections 2 to 5 below."""
    workflow = Workflow("dependent_verification")

    # --------------------------------------------------------------
    # 2. Models: one per stage, each set separately.
    #
    # Classification, extraction, and validation are independent.
    # Mix providers freely, for example classify locally and
    # extract with a hosted model:
    #
    #     workflow.set_model("classification", Model("ollama/llama3.2:1b"))
    #     workflow.set_model("extraction", Model("gpt-4o"))
    #     workflow.set_model("validation", Model("claude-sonnet-4-5"))
    #
    # Here one choice sets all three stages to the same provider.
    # --------------------------------------------------------------
    if choice == "openai":
        model = Model("gpt-4o")
        workflow.set_model("classification", model)
        workflow.set_model("extraction", model)
        workflow.set_model("validation", model)
    elif choice == "anthropic":
        model = Model("claude-sonnet-4-5")
        workflow.set_model("classification", model)
        workflow.set_model("extraction", model)
        workflow.set_model("validation", model)
    elif choice == "fake":
        # Offline scripted answers from the appendix below.
        workflow.set_model(
            "classification", Model("fake", rules=FAKE_RULES["classification"]))
        workflow.set_model(
            "extraction", Model("fake", rules=FAKE_RULES["extraction"]))
        workflow.set_model(
            "validation", Model("fake", rules=FAKE_RULES["validation"]))
    else:  # ollama, a local model, no key needed
        model = Model("ollama/llama3.2:1b")
        workflow.set_model("classification", model)
        workflow.set_model("extraction", model)
        workflow.set_model("validation", model)

    # --------------------------------------------------------------
    # 3. Document classes for classification.
    #
    # Each description is written for the classifier: what this
    # document is, and how it differs from the other classes.
    # --------------------------------------------------------------
    workflow.add_document_class(
        "birth_certificate",
        description="A government record of a birth naming the "
                    "child, the date of birth, and both parents.")
    workflow.add_document_class(
        "marriage_certificate",
        description="A government record of a marriage naming both "
                    "spouses and the date of marriage.")
    workflow.add_document_class(
        "tax_form",
        description="A tax filing naming the taxpayer, the tax "
                    "year, and the filing status.")
    workflow.add_document_class(
        "passport",
        description="A passport identity page naming the holder, "
                    "the date of birth, the passport number, and "
                    "the expiry date.")
    workflow.add_document_class(
        "other",
        description="Anything that is none of the above, for "
                    "example a utility bill.")

    # --------------------------------------------------------------
    # 4. Extraction fields for each class, from section 1.
    #
    # The "other" class gets no fields, so nothing is extracted
    # from documents that land there. The passport rule is a
    # deterministic check: date of birth before expiry date.
    # --------------------------------------------------------------
    workflow.add_fields("birth_certificate", BirthCertificate)
    workflow.add_fields("marriage_certificate", MarriageCertificate)
    workflow.add_fields("tax_form", TaxForm)
    workflow.add_fields("passport", Passport)
    workflow.add_rule("passport", "date_of_birth", "expiry_date")

    # --------------------------------------------------------------
    # 5. Stages on or off.
    #
    # The stages are orientation, classification, extraction,
    # evidence_verification, and validation. A stage that is off
    # makes zero model calls and costs nothing. Orientation is
    # off here because these documents are upright text.
    # --------------------------------------------------------------
    workflow.set_stages(orientation=False)

    return workflow


def main() -> int:
    choice = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    if choice not in ("ollama", "openai", "anthropic", "fake"):
        print(__doc__)
        return 2

    # --------------------------------------------------------------
    # 6. Validate, load documents, run, print.
    #
    # validate() checks every section above and reports problems
    # by step number. run() validates again before processing.
    # --------------------------------------------------------------
    workflow = build_workflow(choice)
    workflow.validate()
    print(workflow.summary())
    print()

    names = ["birth_certificate", "marriage_certificate", "tax_form",
             "passport", "utility_bill"]
    documents = [load_document(DATA / f"{name}.txt") for name in names]
    result = workflow.run(documents)

    print(f"models: {choice}")
    print(f"status: {result.status}")
    print(f"model calls by stage: {result.model_calls}")
    for doc in result.documents:
        print(f"  {doc.doc_id}: class={doc.document_class} "
              f"status={doc.status}")
        for name, item in doc.fields.items():
            supported = item.validation.supported if item.validation else None
            print(f"    {name} = {item.value!r} "
                  f"(evidence page {item.evidence.page}, "
                  f"verbatim={item.evidence.verbatim}, "
                  f"validation={supported})")
    if result.reasons:
        print("human review reasons:")
        for reason in result.reasons:
            print(f"  {reason}")

    # Gold-set eval over the same sample documents. One case
    # plants a wrong marriage year, so the validation catch rate
    # measures whether validation catches it.
    print()
    print("gold-set eval:")
    report = run_evals(workflow, DATA)
    print(report.summary())
    for case in report.results:
        print(f"  {case.case_id}: class={case.predicted_class} "
              f"status={case.status}")
    return 0



# ------------------------------------------------------------------
# Appendix: offline demo mode. Ignore this section.
#
# Scripted answers for the "fake" choice, so the example and the
# eval run with no model and no keys. Each rule fires when its
# match strings appear in the prompt. The certified copy rule
# plants a wrong marriage year (2016 against a 2015 quote) so
# validation has an error to catch. Real workflows do not need
# anything below this line.
# ------------------------------------------------------------------

CLASSIFICATION_RULES = [{'matches': ['You classify documents', 'CERTIFICATE OF LIVE BIRTH'],
  'response': {'document_class': 'birth_certificate',
               'confidence': 0.98,
               'rationale': 'Live birth certificate heading and child details.'}},
 {'matches': ['You classify documents', 'CERTIFICATE OF MARRIAGE'],
  'response': {'document_class': 'marriage_certificate',
               'confidence': 0.97,
               'rationale': 'Marriage certificate heading with two spouses.'}},
 {'matches': ['You classify documents', 'Form 1040'],
  'response': {'document_class': 'tax_form',
               'confidence': 0.96,
               'rationale': 'Individual income tax return form.'}},
 {'matches': ['You classify documents', 'PASSPORT'],
  'response': {'document_class': 'passport',
               'confidence': 0.98,
               'rationale': 'Passport booklet page.'}},
 {'matches': ['You classify documents', 'utility bill'],
  'response': {'document_class': 'other',
               'confidence': 0.9,
               'rationale': 'Utility bill, not an identity document.'}}]

EXTRACTION_RULES = [{'matches': ['You extract structured fields', 'MC-778-COPY'],
  'response': {'fields': {'spouse_one': {'value': 'Anita Rao',
                                         'quote': 'Spouse one: Anita Rao',
                                         'page': 1,
                                         'confidence': 0.98},
                          'spouse_two': {'value': 'Vikram Rao',
                                         'quote': 'Spouse two: Vikram Rao',
                                         'page': 1,
                                         'confidence': 0.98},
                          'marriage_date': {'value': '2016-06-20',
                                            'quote': 'Date of marriage: 2015-06-20',
                                            'page': 1,
                                            'confidence': 0.9},
                          'officiant_signature_present': {'value': True,
                                                          'quote': 'Officiant '
                                                                   'signature: signed',
                                                          'page': 1,
                                                          'confidence': 0.95}}}},
 {'matches': ['You extract structured fields', 'CERTIFICATE OF LIVE BIRTH'],
  'response': {'fields': {'child_name': {'value': 'Maya Rao',
                                         'quote': 'Child name: Maya Rao',
                                         'page': 1,
                                         'confidence': 0.98},
                          'date_of_birth': {'value': '2019-04-12',
                                            'quote': 'Date of birth: 2019-04-12',
                                            'page': 1,
                                            'confidence': 0.98},
                          'mother_name': {'value': 'Anita Rao',
                                          'quote': 'Mother name: Anita Rao',
                                          'page': 1,
                                          'confidence': 0.97},
                          'father_name': {'value': 'Vikram Rao',
                                          'quote': 'Father name: Vikram Rao',
                                          'page': 1,
                                          'confidence': 0.97},
                          'certificate_number': {'value': 'BC-1042',
                                                 'quote': 'Certificate number: BC-1042',
                                                 'page': 1,
                                                 'confidence': 0.96},
                          'registrar_signature_present': {'value': True,
                                                          'quote': 'Registrar '
                                                                   'signature: signed '
                                                                   'and sealed',
                                                          'page': 1,
                                                          'confidence': 0.94}}}},
 {'matches': ['You extract structured fields', 'CERTIFICATE OF MARRIAGE'],
  'response': {'fields': {'spouse_one': {'value': 'Anita Rao',
                                         'quote': 'Spouse one: Anita Rao',
                                         'page': 1,
                                         'confidence': 0.98},
                          'spouse_two': {'value': 'Vikram Rao',
                                         'quote': 'Spouse two: Vikram Rao',
                                         'page': 1,
                                         'confidence': 0.98},
                          'marriage_date': {'value': '2015-06-20',
                                            'quote': 'Date of marriage: 2015-06-20',
                                            'page': 1,
                                            'confidence': 0.97},
                          'officiant_signature_present': {'value': True,
                                                          'quote': 'Officiant '
                                                                   'signature: signed',
                                                          'page': 1,
                                                          'confidence': 0.95}}}},
 {'matches': ['You extract structured fields', 'Form 1040'],
  'response': {'fields': {'taxpayer_name': {'value': 'Vikram Rao',
                                            'quote': 'Taxpayer name: Vikram Rao',
                                            'page': 1,
                                            'confidence': 0.97},
                          'tax_year': {'value': 2025,
                                       'quote': 'Tax year: 2025',
                                       'page': 1,
                                       'confidence': 0.98},
                          'filing_status': {'value': 'married filing jointly',
                                            'quote': 'Filing status: married filing '
                                                     'jointly',
                                            'page': 1,
                                            'confidence': 0.96},
                          'dependent_name': {'value': 'Maya Rao',
                                             'quote': 'Dependent listed: Maya Rao, '
                                                      'daughter',
                                             'page': 1,
                                             'confidence': 0.95}}}},
 {'matches': ['You extract structured fields', 'PASSPORT'],
  'response': {'fields': {'holder_name': {'value': 'Maya Rao',
                                          'quote': 'Holder name: Maya Rao',
                                          'page': 1,
                                          'confidence': 0.98},
                          'date_of_birth': {'value': '2019-04-12',
                                            'quote': 'Date of birth: 2019-04-12',
                                            'page': 1,
                                            'confidence': 0.98},
                          'passport_number': {'value': 'X1234567',
                                              'quote': 'Passport number: X1234567',
                                              'page': 1,
                                              'confidence': 0.97},
                          'expiry_date': {'value': '2030-01-15',
                                          'quote': 'Date of expiry: 2030-01-15',
                                          'page': 1,
                                          'confidence': 0.97}}}}]

VALIDATION_RULES = [{'matches': ['You validate extracted fields', '2016-06-20'],
  'response': {'results': [{'field': 'spouse_one',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote names spouse one.'},
                           {'field': 'spouse_two',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote names spouse two.'},
                           {'field': 'marriage_date',
                            'supported': False,
                            'confidence': 0.99,
                            'reason': 'Quote says 2015-06-20, not 2016-06-20.'},
                           {'field': 'officiant_signature_present',
                            'supported': True,
                            'confidence': 0.95,
                            'reason': 'Quote shows a signed officiant line.'}]}},
 {'matches': ['You validate extracted fields', 'child_name'],
  'response': {'results': [{'field': 'child_name',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote names the child.'},
                           {'field': 'date_of_birth',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote gives the birth date.'},
                           {'field': 'mother_name',
                            'supported': True,
                            'confidence': 0.97,
                            'reason': 'Quote names the mother.'},
                           {'field': 'father_name',
                            'supported': True,
                            'confidence': 0.97,
                            'reason': 'Quote names the father.'},
                           {'field': 'certificate_number',
                            'supported': True,
                            'confidence': 0.96,
                            'reason': 'Quote gives the certificate number.'},
                           {'field': 'registrar_signature_present',
                            'supported': True,
                            'confidence': 0.94,
                            'reason': 'Quote shows the registrar signed.'}]}},
 {'matches': ['You validate extracted fields', 'spouse_one'],
  'response': {'results': [{'field': 'spouse_one',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote names spouse one.'},
                           {'field': 'spouse_two',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote names spouse two.'},
                           {'field': 'marriage_date',
                            'supported': True,
                            'confidence': 0.97,
                            'reason': 'Quote gives the marriage date.'},
                           {'field': 'officiant_signature_present',
                            'supported': True,
                            'confidence': 0.95,
                            'reason': 'Quote shows a signed officiant line.'}]}},
 {'matches': ['You validate extracted fields', 'taxpayer_name'],
  'response': {'results': [{'field': 'taxpayer_name',
                            'supported': True,
                            'confidence': 0.97,
                            'reason': 'Quote names the taxpayer.'},
                           {'field': 'tax_year',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote gives the tax year.'},
                           {'field': 'filing_status',
                            'supported': True,
                            'confidence': 0.96,
                            'reason': 'Quote gives the filing status.'},
                           {'field': 'dependent_name',
                            'supported': True,
                            'confidence': 0.95,
                            'reason': 'Quote lists the dependent.'}]}},
 {'matches': ['You validate extracted fields', 'holder_name'],
  'response': {'results': [{'field': 'holder_name',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote names the holder.'},
                           {'field': 'date_of_birth',
                            'supported': True,
                            'confidence': 0.98,
                            'reason': 'Quote gives the birth date.'},
                           {'field': 'passport_number',
                            'supported': True,
                            'confidence': 0.97,
                            'reason': 'Quote gives the passport number.'},
                           {'field': 'expiry_date',
                            'supported': True,
                            'confidence': 0.97,
                            'reason': 'Quote gives the expiry date.'}]}}]

FAKE_RULES = {
    "classification": CLASSIFICATION_RULES,
    "extraction": EXTRACTION_RULES,
    "validation": VALIDATION_RULES,
}


if __name__ == "__main__":
    raise SystemExit(main())
