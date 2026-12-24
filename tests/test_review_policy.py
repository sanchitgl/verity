"""Field-specific routing and evaluation with scripted providers."""
import unittest
from unittest.mock import patch

from test_python_api import TAX_DOC, TaxForm, api_workflow
from verity import Model, WorkflowError, run_evals


class ReviewPolicyTests(unittest.TestCase):
    def test_required_fields_even_without_verification(self):
        missing = {name: {"value": None, "quote": "", "page": None,
                          "confidence": 0} for name in TaxForm.model_fields}
        workflow = api_workflow(extraction=Model("fake", rules=[{
            "matches": ["You extract structured fields"],
            "response": {"fields": missing}}]))
        workflow.set_stages(evidence_verification=False, validation=False)
        result = workflow.run_one(TAX_DOC)
        self.assertEqual(result.status, "human_review")
        self.assertTrue(any("required field tax_year" in r for r in result.reasons))
        self.assertFalse(result.documents[0].fields["preparer"].problems)

    def test_duplicate_verdicts_in_either_order(self):
        answers = [{"field": name, "supported": True, "confidence": .99}
                   for name in TaxForm.model_fields]
        answers.insert(0, dict(answers[0], supported=False))
        for ordered in (answers, list(reversed(answers))):
            validator = Model("fake", rules=[{
                "matches": ["You validate extracted fields"],
                "response": {"results": ordered}}])
            result = api_workflow(validation=validator).run_one(TAX_DOC)
            self.assertEqual(result.status, "human_review")
            self.assertIn("duplicate validation result", result.reasons[0])

    def test_empty_batch(self):
        with self.assertRaises(WorkflowError):
            api_workflow().run([])

    def test_field_override_and_reset(self):
        workflow = api_workflow()
        baseline = workflow.run_one(TAX_DOC)
        self.assertEqual(baseline.status, "finalize")
        set_limit = workflow.set_field_thresholds
        self.assertIs(set_limit("tax_form", "reference", extraction=.98), workflow)
        result = workflow.run_one(TAX_DOC)
        self.assertEqual(result.model_calls, baseline.model_calls)
        self.assertEqual(result.status, "human_review")
        fields = result.documents[0].fields
        self.assertEqual(fields["reference"].status, "rejected")
        self.assertEqual(fields["tax_year"].status, "accepted")
        set_limit("tax_form", "reference", extraction=.97, validation=.97)
        self.assertEqual(workflow.run_one(TAX_DOC).status, "finalize")
        set_limit("tax_form", "reference", validation=.98)
        result = workflow.run_one(TAX_DOC)
        self.assertTrue(any("validator confidence" in r for r in result.reasons))
        set_limit("tax_form", "reference")
        self.assertEqual(workflow.run_one(TAX_DOC).status, "finalize")

    def test_inherit_later_global_changes(self):
        workflow = api_workflow()
        workflow.set_field_thresholds("tax_form", "aliases", extraction=0)
        workflow.set_thresholds(extraction=.94)
        self.assertEqual(workflow.run_one(TAX_DOC).status, "finalize")
        workflow.set_field_thresholds("tax_form", "aliases")
        self.assertEqual(workflow.run_one(TAX_DOC).status, "human_review")

    def test_invalid_override(self):
        workflow = api_workflow()
        for value in (True, -.1, 1.1, float("nan"), "0.9"):
            with self.subTest(value=value), self.assertRaises(WorkflowError):
                workflow.set_field_thresholds("tax_form", "reference", validation=value)
        for cls, field in [("other", "reference"), ("typo", "reference")]:
            with self.assertRaises(WorkflowError):
                workflow.set_field_thresholds(cls, field, extraction=.5)

    def score(self, workflow, cases):
        with patch("verity.evaluation.load_cases", return_value=cases), \
                patch("verity.evaluation.load_document", return_value=TAX_DOC):
            return run_evals(workflow, ".")

    def test_exact_risk_on_labeled_cases(self):
        cases = [{"file": "a", "expected_class": "tax_form"},
                 {"file": "b", "expected_fields": {"tax_year": "02025"}},
                 {"file": "c", "expected_fields": {"absent": None}},
                 {"file": "d"},
                 {"file": "e", "expected_class": "other"}]
        report = self.score(api_workflow(), cases)
        self.assertEqual(report.field_accuracy, 1.0)  # legacy metric
        self.assertEqual(report.coverage, 1.0)
        self.assertEqual(report.finalized_labeled, 4)
        self.assertEqual(report.incorrect_finalizations, 3)
        self.assertEqual(report.selective_risk, .75)
        self.assertIsNone(report.results[3].exact_match)

    def test_no_finalizations_or_labels(self):
        workflow = api_workflow().set_thresholds(extraction=1)
        report = self.score(workflow, [{"file": "a", "expected_class": "tax_form"}])
        self.assertEqual(report.coverage, 0)
        self.assertIsNone(report.selective_risk)
        self.assertIn("selective risk (exact): n/a", report.summary())
        self.assertIsNone(self.score(workflow, [{"file": "b"}]).coverage)

    def test_mixed_coverage(self):
        workflow = api_workflow()
        good = workflow.run_one(TAX_DOC)
        review = workflow.set_thresholds(extraction=1).run_one(TAX_DOC)
        with patch.object(workflow, "run_one", side_effect=[good, review]):
            report = self.score(workflow, [
                {"file": "a", "expected_fields": {"tax_year": 2025}},
                {"file": "b", "expected_fields": {"tax_year": 2024}}])
        self.assertEqual(report.coverage, .5)
        self.assertEqual(report.selective_risk, 0)
        self.assertEqual(report.incorrect_finalizations, 0)
