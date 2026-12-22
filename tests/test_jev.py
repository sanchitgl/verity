"""Native TypeSafe Jev support, verified with a stub transport.

No live key is used. The stub records the request Jev would
receive and returns answers in the documented System One shape.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verity import Contract, DocumentInput, Model, Workflow, WorkflowError
from verity.providers import JevProvider, ProviderError, build_provider

CLASSIFY_PAYLOAD = {
    "stage": "classification", "task": "document_classification",
    "input": {
        "doc_id": "doc1",
        "classes": [
            {"name": "marriage_certificate",
             "description": "A government record of a marriage."},
            {"name": "tax_form", "description": "A tax return."},
            {"name": "other", "description": ""},
        ],
        "text": "CERTIFICATE OF MARRIAGE\nSpouse One: Maya Rao",
    },
}

VALIDATE_PAYLOADS = [
    {"stage": "validation", "task": "evidence_support",
     "input": {"doc_id": "doc1", "field": "spouse_one",
               "meaning": "First spouse.", "value": "Maya Rao",
               "evidence_quote": "Spouse One: Maya Rao", "page": 1}},
    {"stage": "validation", "task": "evidence_support",
     "input": {"doc_id": "doc1", "field": "marriage_year",
               "meaning": "", "value": 1999,
               "evidence_quote": "Married in 2021", "page": 1}},
]


def stub_transport(answers, seen=None):
    def transport(url, headers, body, timeout):
        if seen is not None:
            seen["url"] = url
            seen["headers"] = dict(headers)
            seen["body"] = json.loads(body)
        return {"model": "jev-1.16.0", "answers": answers,
                "usage": {"input_tokens": 42}}
    return transport


class JevShorthandTests(unittest.TestCase):
    def test_jev_shorthand_resolves(self):
        for name in ("jev-1.16.0", "jev-latest", "jev-1.13.0"):
            model = Model(name)
            self.assertEqual(model.provider, "jev")
            self.assertEqual(model.model, name)
            self.assertEqual(model.api_key_env, "TYPESAFE_API_KEY")
            self.assertEqual(JevProvider(model).endpoint,
                             "https://api.typesafe.ai/v1/systemone")

    def test_jev_overrides_win(self):
        model = Model("jev-1.16.0",
                      base_url="https://proxy.example.com/v1",
                      api_key_env="MY_KEY")
        self.assertEqual(model.api_key_env, "MY_KEY")
        self.assertEqual(JevProvider(model).endpoint,
                         "https://proxy.example.com/v1/systemone")
        model = Model("jev-1.16.0",
                      endpoint_url="https://x.example.com/decide")
        self.assertEqual(JevProvider(model).endpoint,
                         "https://x.example.com/decide")

    def test_unknown_shorthand_still_raises(self):
        with self.assertRaises(WorkflowError):
            Model("some-random-model")

    def test_build_provider_returns_jev(self):
        self.assertIsInstance(build_provider(Model("jev-1.16.0")),
                              JevProvider)


class JevProviderTests(unittest.TestCase):
    def provider(self, answers, seen=None):
        return JevProvider(Model("jev-1.16.0"),
                           transport=stub_transport(answers, seen))

    def test_classification_request_and_answer(self):
        seen = {}
        provider = self.provider(
            {"document_class": {
                "type": "choice", "choice": "marriage_certificate",
                "probabilities": {"marriage_certificate": 0.93,
                                  "tax_form": 0.04, "other": 0.02,
                                  "unknown": 0.01},
                "confidence": 0.91}}, seen)
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "test-key"}):
            result = provider.decide(CLASSIFY_PAYLOAD, stage="classification")
        self.assertEqual(result.label, "marriage_certificate")
        self.assertEqual(result.confidence, 0.91)
        self.assertEqual(result.provider, "jev")
        body = seen["body"]
        self.assertEqual(seen["url"],
                         "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(seen["headers"]["Authorization"],
                         "Bearer test-key")
        self.assertEqual(body["model"], "jev-1.16.0")
        self.assertIn("CERTIFICATE OF MARRIAGE", body["state"])
        question = body["questions"]["document_class"]
        self.assertEqual(question["type"], "choice")
        self.assertEqual(
            question["criteria"]["marriage_certificate"],
            "A government record of a marriage.")
        self.assertIsNone(question["criteria"]["other"])
        self.assertIn("unknown", question["criteria"])

    def test_classification_confidence_falls_back_to_probability(self):
        provider = self.provider(
            {"document_class": {
                "type": "choice", "choice": "tax_form",
                "probabilities": {"tax_form": 0.77}}})
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            result = provider.decide(CLASSIFY_PAYLOAD, stage="classification")
        self.assertEqual(result.label, "tax_form")
        self.assertEqual(result.confidence, 0.77)

    def test_validation_noul_supported_and_unsupported_one_call(self):
        seen = {}
        calls = []

        def transport(url, headers, body, timeout):
            calls.append(body)
            seen["body"] = json.loads(body)
            return {"model": "jev-1.16.0", "answers": {
                "spouse_one": {"type": "noul", "noul": 0.98},
                "marriage_year": {"type": "noul", "noul": 0.12}}}

        provider = JevProvider(Model("jev-1.16.0"), transport=transport)
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            results = provider.decide_many(VALIDATE_PAYLOADS,
                                           stage="validation")
        self.assertEqual(len(calls), 1)  # both fields, one Jev call
        questions = seen["body"]["questions"]
        self.assertEqual(set(questions), {"spouse_one", "marriage_year"})
        self.assertEqual(questions["spouse_one"]["type"], "noul")
        self.assertIn("Maya Rao", questions["spouse_one"]["instructions"])
        self.assertIn("Spouse One: Maya Rao",
                      questions["spouse_one"]["instructions"])
        self.assertTrue(results[0].supported)
        self.assertEqual(results[0].label, "supported")
        self.assertAlmostEqual(results[0].confidence, 0.98)
        self.assertFalse(results[1].supported)
        self.assertEqual(results[1].label, "unsupported")
        self.assertAlmostEqual(results[1].confidence, 0.88)

    def test_validation_single_decide(self):
        provider = self.provider(
            {"spouse_one": {"type": "noul", "noul": 0.5}})
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            result = provider.decide(VALIDATE_PAYLOADS[0], stage="validation")
        self.assertTrue(result.supported)

    def test_orientation_choice(self):
        seen = {}
        provider = self.provider(
            {"rotation": {"type": "choice", "choice": "90",
                          "probabilities": {"90": 0.88},
                          "confidence": 0.85}}, seen)
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            result = provider.decide(
                {"stage": "orientation", "task": "orientation_detection",
                 "input": {"doc_id": "d", "page": 1, "text": "sideways",
                           "image_ref": "", "known_rotation": 0}},
                stage="orientation")
        self.assertEqual(result.label, "90")
        self.assertEqual(result.confidence, 0.85)
        criteria = seen["body"]["questions"]["rotation"]["criteria"]
        self.assertEqual(set(criteria), {"0", "90", "180", "270"})

    def test_missing_key_names_typesafe_api_key(self):
        provider = self.provider({})
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(WorkflowError) as caught:
                provider.decide(CLASSIFY_PAYLOAD, stage="classification")
        self.assertIn("TYPESAFE_API_KEY", str(caught.exception))

    def test_malformed_responses_raise_provider_error(self):
        bad_answers = [
            {},  # missing answer
            {"document_class": {"type": "choice", "choice": "nope",
                                "confidence": 0.9}},
            {"document_class": {"type": "choice",
                                "choice": "tax_form"}},  # no confidence
            {"document_class": {"type": "choice", "choice": "tax_form",
                                "confidence": 7}},
        ]
        for answers in bad_answers:
            provider = self.provider(answers)
            with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
                with self.assertRaises(ProviderError):
                    provider.decide(CLASSIFY_PAYLOAD, stage="classification")

        def no_answers(url, headers, body, timeout):
            return {"model": "jev-1.16.0"}

        provider = JevProvider(Model("jev-1.16.0"), transport=no_answers)
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            with self.assertRaises(ProviderError):
                provider.decide(CLASSIFY_PAYLOAD, stage="classification")

    def test_malformed_noul_raises(self):
        provider = self.provider(
            {"spouse_one": {"type": "noul", "noul": 1.5},
             "marriage_year": {"type": "noul", "noul": 0.1}})
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            with self.assertRaises(ProviderError):
                provider.decide_many(VALIDATE_PAYLOADS, stage="validation")

    def test_extraction_task_rejected_by_provider(self):
        provider = self.provider({})
        with self.assertRaises(ProviderError) as caught:
            provider.decide({"stage": "extraction", "task": "extract",
                             "input": {}}, stage="extraction")
        self.assertIn("Extraction needs a chat model",
                      str(caught.exception))


class Certificate(Contract):
    holder: str
    amount: int


def jev_workflow(extraction):
    workflow = Workflow("jev_test")
    workflow.set_model("classification", Model("jev-1.16.0"))
    workflow.set_model("extraction", extraction)
    workflow.set_model("validation", Model("jev-1.16.0"))
    workflow.add_document_class(
        "certificate", description="A certificate naming a holder.")
    workflow.add_document_class("other", description="Anything else.")
    workflow.add_fields("certificate", Certificate)
    workflow.set_stages(orientation=False)
    return workflow


class JevWorkflowTests(unittest.TestCase):
    def test_jev_extraction_rejected_at_validate(self):
        workflow = jev_workflow(Model("jev-1.16.0"))
        with self.assertRaises(WorkflowError) as caught:
            workflow.validate()
        self.assertIn("Jev cannot extract", str(caught.exception))

    def test_jev_default_model_extraction_rejected(self):
        workflow = Workflow("jev_default")
        workflow.set_default_model(Model("jev-1.16.0"))
        workflow.add_document_class(
            "certificate", description="A certificate naming a holder.")
        workflow.add_fields("certificate", Certificate)
        workflow.set_stages(orientation=False)
        with self.assertRaises(WorkflowError) as caught:
            workflow.validate()
        self.assertIn("Jev cannot extract", str(caught.exception))

    def test_end_to_end_with_stub_jev(self):
        # Jev classifies and validates, a fake chat model extracts.
        # Both validation fields must arrive in one Jev call.
        jev_calls = []

        def transport(url, headers, body, timeout):
            request = json.loads(body)
            jev_calls.append(request)
            questions = request["questions"]
            if "document_class" in questions:
                return {"model": "jev-1.16.0", "answers": {
                    "document_class": {
                        "type": "choice", "choice": "certificate",
                        "probabilities": {"certificate": 0.95},
                        "confidence": 0.94}}}
            return {"model": "jev-1.16.0", "answers": {
                field: {"type": "noul", "noul": 0.97}
                for field in questions}}

        extraction = Model("fake", rules=[
            {"matches": ["You extract structured fields", "CERTIFICATE"],
             "response": {"fields": {
                 "holder": {"value": "Maya Rao",
                            "quote": "Holder: Maya Rao",
                            "page": 1, "confidence": 0.97},
                 "amount": {"value": 1200, "quote": "Amount: 1200",
                            "page": 1, "confidence": 0.96}}}}])
        workflow = jev_workflow(extraction)
        jev = JevProvider(Model("jev-1.16.0"), transport=transport)
        workflow.set_provider("classification", jev)
        workflow.set_provider("validation", jev)
        doc = DocumentInput.from_text(
            "CERTIFICATE\nHolder: Maya Rao\nAmount: 1200", doc_id="cert1")
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "k"}):
            result = workflow.run([doc])
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["classification"], 1)
        self.assertEqual(result.model_calls["validation"], 1)
        self.assertEqual(len(jev_calls), 2)
        validation_questions = jev_calls[1]["questions"]
        self.assertEqual(set(validation_questions), {"holder", "amount"})

    def test_jev_classification_and_validation_validate(self):
        workflow = jev_workflow(Model("gpt-4o"))
        workflow.validate()  # no key needed to validate setup
        self.assertIsInstance(workflow.providers["classification"],
                              JevProvider)
        self.assertIsInstance(workflow.providers["validation"],
                              JevProvider)


if __name__ == "__main__":
    unittest.main()
