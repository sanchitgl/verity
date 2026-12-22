"""Offline copy of the dependent verification example for tests.

The example in examples/dependent_verification.py is plain user
code that runs a local Ollama model, so tests cannot import it.
This helper mirrors its contracts, classes, and fields, with
scripted fake models in place of Ollama, so the test suite and
the gold-set eval run offline with no model and no keys. The
certified copy rule plants a wrong marriage year (2016 against
a 2015 quote) so validation has an error to catch.
"""
from datetime import date
from typing import Optional

from pydantic import Field

from verity import Contract, Model, Workflow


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


def build_workflow() -> Workflow:
    """The example workflow, with scripted models for tests."""
    workflow = Workflow("dependent_verification")
    workflow.set_model(
        "classification", Model("fake", rules=FAKE_RULES["classification"]))
    workflow.set_model(
        "extraction", Model("fake", rules=FAKE_RULES["extraction"]))
    workflow.set_model(
        "validation", Model("fake", rules=FAKE_RULES["validation"]))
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
    workflow.add_fields("birth_certificate", BirthCertificate)
    workflow.add_fields("marriage_certificate", MarriageCertificate)
    workflow.add_fields("tax_form", TaxForm)
    workflow.add_fields("passport", Passport)
    workflow.add_rule("passport", "date_of_birth", "expiry_date")
    workflow.set_stages(orientation=False)
    return workflow


# Scripted answers. Each rule fires when its match strings
# appear in the prompt.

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
