"""Tests for the reliability pipeline: setup, schemas, stages, toggles."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "examples" / "dependent_verification"))

from pydantic import ValidationError

from verity import (
    Contract,
    DocumentInput,
    DocumentType,
    FakeProvider,
    Model,
    Stages,
    Workflow,
    WorkflowError,
    load_document,
    run_evals,
)
from verity.providers import (
    DecisionHttpProvider,
    OpenAICompatibleProvider,
    strict_json_schema,
)
from verity.resolver import DeterministicResolver, normalize
from verity.results import FieldCandidate
from verity.schemas import extraction_model
from workflow import build_workflow

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dependent_verification"


class Certificate(Contract):
    holder: str
    amount: int


CLASSES = [
    DocumentType("certificate", "A certificate naming a holder.",
                 Certificate, authority=2),
    DocumentType("other", "Anything else.", authority=0),
]

CLASSIFICATION_RULES = [
    {"matches": ["You classify documents", "CERTIFICATE"],
     "response": {"document_class": "certificate", "confidence": 0.95,
                  "rationale": "certificate heading"}},
]
EXTRACTION_RULES = [
    {"matches": ["You extract structured fields", "CERTIFICATE"],
     "response": {"fields": {
         "holder": {"value": "Maya Rao", "quote": "Holder: Maya Rao",
                    "page": 1, "confidence": 0.97},
         "amount": {"value": 1200, "quote": "Amount: 1200",
                    "page": 1, "confidence": 0.96},
     }}},
]
VALIDATION_RULES = [
    {"matches": ["You validate extracted fields"],
     "response": {"results": [
         {"field": "holder", "supported": True, "confidence": 0.97,
          "reason": "quote names holder"},
         {"field": "amount", "supported": True, "confidence": 0.97,
          "reason": "quote gives amount"},
     ]}},
]

DOC = DocumentInput.from_text("CERTIFICATE\nHolder: Maya Rao\nAmount: 1200",
                              doc_id="cert1")


def make_workflow(*, stages=None, thresholds=None, resolver_options=None,
                  fixed_class="", classes=None, providers=None,
                  classification="default", extraction="default",
                  validation="default", orientation=None) -> Workflow:
    """API construction with fake stage models. Pass False for a
    stage model to leave that stage without one."""
    def stage_model(value, rules):
        if value == "default":
            return Model("fake", rules=copy.deepcopy(rules))
        return value or None

    return Workflow(
        name="test",
        classes=classes if classes is not None else CLASSES,
        classification=stage_model(classification, CLASSIFICATION_RULES),
        extraction=stage_model(extraction, EXTRACTION_RULES),
        validation=stage_model(validation, VALIDATION_RULES),
        orientation=orientation,
        stages=stages,
        thresholds=thresholds,
        resolver_options=resolver_options,
        fixed_class=fixed_class,
        providers=providers,
    )


class SetupTests(unittest.TestCase):
    def test_example_workflow_builds(self):
        workflow = build_workflow()
        self.assertEqual(workflow._spec.name, "dependent_verification")
        self.assertEqual(len(workflow._spec.classes), 5)
        self.assertFalse(workflow._spec.stages.orientation)
        self.assertTrue(workflow._spec.stages.validation)

    def test_unknown_threshold_key_rejected_with_path(self):
        with self.assertRaises(WorkflowError) as ctx:
            make_workflow(thresholds={"nonsense": 1})
        self.assertIn("nonsense", str(ctx.exception))

    def test_threshold_out_of_range_rejected(self):
        with self.assertRaises(WorkflowError):
            make_workflow(thresholds={"classification_min_confidence": 1.5})

    def test_extraction_without_classification_or_fixed_class_rejected(self):
        with self.assertRaises(WorkflowError) as ctx:
            make_workflow(stages=Stages(classification=False))
        self.assertIn("fixed_class", str(ctx.exception))

    def test_validation_without_extraction_rejected(self):
        with self.assertRaises(WorkflowError):
            make_workflow(stages=Stages(
                extraction=False, validation=True,
                evidence_verification=False, conflict_resolution=False))

    def test_conflict_resolution_without_extraction_rejected(self):
        with self.assertRaises(WorkflowError):
            make_workflow(stages=Stages(
                extraction=False, validation=False,
                evidence_verification=False, conflict_resolution=True))

    def test_evidence_verification_without_extraction_rejected(self):
        with self.assertRaises(WorkflowError):
            make_workflow(stages=Stages(
                extraction=False, validation=False,
                evidence_verification=True, conflict_resolution=False))

    def test_enabled_stage_without_model_rejected(self):
        with self.assertRaises(WorkflowError) as ctx:
            make_workflow(validation=False)
        self.assertIn("validation", str(ctx.exception))

    def test_disabled_stage_needs_no_model(self):
        workflow = make_workflow(stages=Stages(validation=False),
                                 validation=False)
        self.assertFalse(workflow._spec.stages.validation)
        self.assertNotIn("validation", workflow.providers)

    def test_decision_provider_cannot_extract(self):
        with self.assertRaises(WorkflowError):
            make_workflow(extraction=Model(
                provider="decision_http",
                endpoint_url="http://localhost:9/decide"))

    def test_duplicate_document_types_rejected(self):
        with self.assertRaises(WorkflowError):
            make_workflow(classes=CLASSES + [CLASSES[0]])

    def test_reserved_resolver_mode_fails_loudly(self):
        with self.assertRaises(WorkflowError):
            make_workflow(resolver_options={"mode": "hybrid"})

    def test_fixed_class_must_exist(self):
        with self.assertRaises(WorkflowError):
            make_workflow(fixed_class="nope")

    def test_classes_must_be_document_types(self):
        with self.assertRaises(WorkflowError):
            make_workflow(classes=[{"name": "certificate"}])


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.model = extraction_model(make_workflow()._spec.classes[0])

    def test_valid_extraction_parses(self):
        parsed = self.model.model_validate({"fields": {
            "holder": {"value": "Maya Rao", "quote": "Holder: Maya Rao",
                       "page": 1, "confidence": 0.9},
            "amount": {"value": 1200, "quote": "Amount: 1200",
                       "page": 1, "confidence": 1},
        }})
        self.assertEqual(parsed.fields.amount.value, 1200)

    def test_string_where_integer_belongs_fails_with_path(self):
        with self.assertRaises(ValidationError) as ctx:
            self.model.model_validate({"fields": {
                "holder": {"value": "Maya Rao", "quote": "q", "page": 1,
                           "confidence": 0.9},
                "amount": {"value": "1200", "quote": "q", "page": 1,
                           "confidence": 0.9},
            }})
        self.assertIn("fields.amount.value",
                      ".".join(str(p) for p in ctx.exception.errors()[0]["loc"]))

    def test_boolean_is_not_an_integer(self):
        with self.assertRaises(ValidationError):
            self.model.model_validate({"fields": {
                "holder": {"value": "Maya Rao", "quote": "q", "page": 1,
                           "confidence": 0.9},
                "amount": {"value": True, "quote": "q", "page": 1,
                           "confidence": 0.9},
            }})

    def test_missing_quote_fails(self):
        with self.assertRaises(ValidationError):
            self.model.model_validate({"fields": {
                "holder": {"value": "Maya Rao", "page": 1, "confidence": 0.9},
                "amount": {"value": 1, "quote": "q", "page": 1, "confidence": 0.9},
            }})

    def test_extra_field_fails(self):
        with self.assertRaises(ValidationError):
            self.model.model_validate({"fields": {
                "holder": {"value": "Maya Rao", "quote": "q", "page": 1,
                           "confidence": 0.9},
                "amount": {"value": 1, "quote": "q", "page": 1, "confidence": 0.9},
                "surprise": {"value": 1, "quote": "q", "page": 1, "confidence": 0.9},
            }})

    def test_confidence_out_of_range_fails(self):
        with self.assertRaises(ValidationError):
            self.model.model_validate({"fields": {
                "holder": {"value": "Maya Rao", "quote": "q", "page": 1,
                           "confidence": 1.4},
                "amount": {"value": 1, "quote": "q", "page": 1, "confidence": 0.9},
            }})


class ToggleTests(unittest.TestCase):
    def test_disabled_orientation_and_validation_make_zero_calls(self):
        workflow = make_workflow(
            stages=Stages(orientation=False, validation=False),
            validation=False)
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["orientation"], 0)
        self.assertEqual(result.model_calls["validation"], 0)
        self.assertIn("orientation", result.stages_skipped)
        self.assertIn("validation", result.stages_skipped)
        skipped = [e for e in result.audit
                   if e.decision == "skipped by stage toggle"]
        self.assertEqual({e.stage for e in skipped},
                         {"orientation", "validation"})
        for stage in ("classification", "extraction"):
            provider = workflow.providers[stage]
            self.assertEqual(provider.calls_for(stage), 1)

    def test_classification_disabled_with_fixed_class_still_extracts(self):
        workflow = make_workflow(
            fixed_class="certificate",
            stages=Stages(classification=False),
            classification=False)
        self.assertNotIn("classification", workflow.providers)
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.documents[0].document_class, "certificate")
        self.assertEqual(result.documents[0].classification.source, "fixed")
        self.assertEqual(result.model_calls["classification"], 0)
        self.assertEqual(result.model_calls["extraction"], 1)

    def test_extraction_disabled_classifies_only(self):
        workflow = make_workflow(
            stages=Stages(extraction=False, validation=False,
                          evidence_verification=False,
                          conflict_resolution=False),
            extraction=False, validation=False)
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.documents[0].fields, {})
        self.assertEqual(result.model_calls["extraction"], 0)
        self.assertEqual(result.model_calls["classification"], 1)

    def test_conflict_resolution_disabled_resolves_nothing(self):
        result = make_workflow(
            stages=Stages(conflict_resolution=False)).run_one(DOC)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.resolved_fields, {})
        self.assertIn("conflict_resolution", result.stages_skipped)

    def _fabricated_quote_workflow(self, stages=None):
        rules = copy.deepcopy(EXTRACTION_RULES)
        rules[0]["response"]["fields"]["holder"]["quote"] = \
            "Holder: Someone Else"
        return make_workflow(
            stages=stages,
            extraction=Model("fake", rules=rules))

    def test_evidence_verification_disabled_skips_verbatim(self):
        workflow = self._fabricated_quote_workflow(
            stages=Stages(evidence_verification=False))
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "finalize")
        field = result.documents[0].fields["holder"]
        self.assertIsNone(field.evidence.verbatim)

    def test_evidence_verification_catches_fabricated_quote(self):
        result = self._fabricated_quote_workflow().run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertFalse(result.documents[0].fields["holder"].evidence.verbatim)


class OrientationTests(unittest.TestCase):
    def _workflow(self, orientation_model):
        return make_workflow(stages=Stages(orientation=True),
                             orientation=orientation_model)

    def test_orientation_via_decision_provider(self):
        workflow = self._workflow(Model(
            "fake", interface="decision",
            rules=[{"matches": ["orientation_detection"],
                    "response": {"label": "90", "confidence": 0.93,
                                 "reason": "sideways text"}}]))
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "finalize")
        decision = result.documents[0].orientation[0]
        self.assertEqual(decision.detected_rotation, 90)
        self.assertEqual(decision.correction, 270)
        self.assertEqual(result.model_calls["orientation"], 1)

    def test_orientation_via_chat_provider(self):
        workflow = self._workflow(Model(
            "fake",
            rules=[{"matches": ["detect page orientation"],
                    "response": {"pages": [
                        {"page": 1, "rotation": 180, "confidence": 0.9,
                         "reason": "upside down"}]}}]))
        result = workflow.run_one(DOC)
        decision = result.documents[0].orientation[0]
        self.assertEqual(decision.detected_rotation, 180)
        self.assertEqual(decision.correction, 180)

    def test_low_orientation_confidence_routes_to_review(self):
        workflow = self._workflow(Model(
            "fake", interface="decision",
            rules=[{"matches": ["orientation_detection"],
                    "response": {"label": "0", "confidence": 0.4}}]))
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertEqual(result.model_calls["classification"], 0)

    def test_bad_orientation_label_routes_to_review(self):
        workflow = self._workflow(Model(
            "fake", interface="decision",
            rules=[{"matches": ["orientation_detection"],
                    "response": {"label": "45", "confidence": 0.9}}]))
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "human_review")


class WorkflowTests(unittest.TestCase):
    def test_full_pipeline_finalizes_and_resolves(self):
        result = make_workflow().run_one(DOC)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.resolved_fields["holder"].value, "Maya Rao")
        self.assertEqual(result.model_calls["classification"], 1)
        self.assertEqual(result.model_calls["extraction"], 1)
        self.assertEqual(result.model_calls["validation"], 1)
        json.dumps(result.to_dict())  # serializable end to end

    def test_repair_retry_recovers_from_bad_output(self):
        queue = [
            {"fields": {"holder": {"value": "Maya Rao", "quote": "Holder: Maya Rao",
                                   "page": 1, "confidence": 0.97},
                        "amount": {"value": "1200", "quote": "Amount: 1200",
                                   "page": 1, "confidence": 0.96}}},
            {"fields": {"holder": {"value": "Maya Rao", "quote": "Holder: Maya Rao",
                                   "page": 1, "confidence": 0.97},
                        "amount": {"value": 1200, "quote": "Amount: 1200",
                                   "page": 1, "confidence": 0.96}}},
        ]
        workflow = make_workflow(providers={
            "extraction": FakeProvider(queue=queue)})
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["extraction"], 2)
        repair = [e for e in result.audit
                  if e.stage == "extraction" and e.attempt == 1]
        self.assertIn("fields.amount.value", repair[0].decision)

    def test_unrepairable_output_routes_to_review_with_errors(self):
        bad = {"fields": {"holder": {"value": 42, "quote": "q", "page": 1,
                                     "confidence": 0.9},
                          "amount": {"value": "x", "quote": "q", "page": 1,
                                     "confidence": 0.9}}}
        workflow = make_workflow(providers={
            "extraction": FakeProvider(queue=[bad, bad])})
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertIn("fields.holder.value", result.reasons[0])

    def test_validator_rejection_routes_to_review(self):
        rules = copy.deepcopy(VALIDATION_RULES)
        rules[0]["response"]["results"][0] = {
            "field": "holder", "supported": False, "confidence": 0.99,
            "reason": "quote is about someone else"}
        workflow = make_workflow(validation=Model("fake", rules=rules))
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertEqual(result.documents[0].fields["holder"].status, "rejected")

    def test_missing_required_field_routes_to_review(self):
        rules = copy.deepcopy(EXTRACTION_RULES)
        rules[0]["response"]["fields"]["holder"] = {
            "value": None, "quote": "", "page": None, "confidence": 0}
        workflow = make_workflow(extraction=Model("fake", rules=rules))
        result = workflow.run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertEqual(result.documents[0].fields["holder"].status, "missing")

    def test_cross_field_date_rule(self):
        workflow = build_workflow()
        doc = load_document(EXAMPLE / "data" / "passport.txt")
        result = workflow.run_one(doc)
        self.assertEqual(result.status, "finalize")


class ResolverTests(unittest.TestCase):
    def candidate(self, value, doc, authority):
        return FieldCandidate(field="amount", value=value, doc_id=doc,
                              document_class="certificate", authority=authority)

    def test_higher_authority_wins_and_superseded_recorded(self):
        resolved, conflicts = DeterministicResolver().resolve([
            self.candidate(100, "a", 1), self.candidate(200, "b", 3)])
        self.assertEqual(conflicts, [])
        self.assertEqual(resolved["amount"].value, 200)
        self.assertEqual(len(resolved["amount"].superseded), 1)

    def test_equal_authority_disagreement_escalates_any_order(self):
        for order in ([100, 200], [200, 100]):
            resolved, conflicts = DeterministicResolver().resolve([
                self.candidate(order[0], "a", 2),
                self.candidate(order[1], "b", 2)])
            self.assertEqual(conflicts, ["amount"])
            self.assertIsNone(resolved["amount"].value)

    def test_corroboration_counted(self):
        resolved, _ = DeterministicResolver().resolve([
            self.candidate("Maya Rao", "a", 2),
            self.candidate("maya  rao", "b", 3)])
        self.assertEqual(resolved["amount"].corroborations, 1)
        self.assertEqual(resolved["amount"].sources, ["a", "b"])

    def test_normalize(self):
        self.assertEqual(normalize("$1,200.00"), 1200)
        self.assertEqual(normalize("  Maya   Rao "), "maya rao")


class ProviderTests(unittest.TestCase):
    def test_decision_http_shape_with_stub_transport(self):
        def transport(url, headers, body, timeout):
            payload = json.loads(body)
            self.assertEqual(payload["task"], "orientation_detection")
            return {"label": 90, "confidence": 0.88, "reason": "sideways"}

        provider = DecisionHttpProvider(
            Model(provider="decision_http",
                  endpoint_url="http://localhost:9/decide"),
            transport=transport)
        result = provider.decide(
            {"stage": "orientation", "task": "orientation_detection",
             "input": {"page": 1}}, stage="orientation")
        self.assertEqual(result.label, "90")
        self.assertEqual(result.confidence, 0.88)

    def test_decision_confidence_out_of_range_rejected(self):
        provider = DecisionHttpProvider(
            Model(provider="decision_http",
                  endpoint_url="http://localhost:9/decide"),
            transport=lambda *a: {"label": "x", "confidence": 7})
        with self.assertRaises(Exception):
            provider.decide({}, stage="classification")

    def test_openai_compatible_shape_with_stub_transport(self):
        seen = {}

        def transport(url, headers, body, timeout):
            seen["url"] = url
            seen["body"] = json.loads(body)
            return {"model": "gpt-4o", "choices": [
                {"message": {"content": "{\"document_class\": \"certificate\", "
                                        "\"confidence\": 0.9, \"rationale\": \"ok\"}"}}]}

        provider = OpenAICompatibleProvider(
            Model("gpt-4o", temperature=None, api_key_env=""), transport=transport)
        from verity import Message
        response = provider.complete(
            [Message(role="user", content="hi")],
            response_schema={"type": "object"}, stage="classification")
        self.assertIn("certificate", response.text)
        self.assertEqual(seen["body"]["response_format"]["type"], "json_schema")
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        # No temperature declared means none on the wire. Some
        # endpoints reject a temperature below their default, so
        # leaving it out of Model(...) must leave it out here.
        self.assertNotIn("temperature", seen["body"])

    def test_explicit_temperature_is_sent(self):
        seen = {}

        def transport(url, headers, body, timeout):
            seen["body"] = json.loads(body)
            return {"choices": [{"message": {"content": "{}"}}]}

        provider = OpenAICompatibleProvider(
            Model("gpt-4o", temperature=0.0, api_key_env=""), transport=transport)
        from verity import Message
        provider.complete([Message(role="user", content="hi")],
                          stage="classification")
        self.assertEqual(seen["body"]["temperature"], 0.0)

    def test_strict_json_schema_normalizes_for_strict_endpoints(self):
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "confidence": {"type": "number", "minimum": 0.0,
                               "maximum": 1.0},
                "rationale": {"type": "string", "default": ""},
                "format": {"type": "string"},
                "when": {"type": "string", "format": "date"},
                "nested": {"type": "object", "properties": {
                    "reason": {"type": "string", "default": ""}}},
            },
            "required": ["confidence"],
        }
        strict = strict_json_schema(schema)
        self.assertEqual(sorted(strict["required"]),
                         sorted(strict["properties"]))
        self.assertFalse(strict["additionalProperties"])
        confidence = strict["properties"]["confidence"]
        self.assertNotIn("minimum", confidence)
        self.assertNotIn("maximum", confidence)
        self.assertIn("minimum=0.0", confidence["description"])
        self.assertNotIn("default", strict["properties"]["rationale"])
        # A field named like a keyword is a field, not a constraint.
        self.assertIn("format", strict["properties"])
        self.assertNotIn("format", strict["properties"]["when"])
        nested = strict["properties"]["nested"]
        self.assertEqual(nested["required"], ["reason"])
        self.assertFalse(nested["additionalProperties"])


class ExampleTests(unittest.TestCase):
    def test_demo_batch_and_eval(self):
        workflow = build_workflow()
        names = ["birth_certificate", "marriage_certificate", "tax_form",
                 "passport", "utility_bill"]
        documents = [load_document(EXAMPLE / "data" / f"{name}.txt")
                     for name in names]
        result = workflow.run(documents)
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.conflicts, [])
        dob = result.resolved_fields["date_of_birth"]
        self.assertEqual(dob.value, "2019-04-12")
        self.assertEqual(dob.corroborations, 1)
        self.assertEqual(result.model_calls["orientation"], 0)
        report = run_evals(workflow, EXAMPLE / "data")
        self.assertEqual(report.cases, 6)
        self.assertEqual(report.classification_accuracy, 1.0)
        self.assertAlmostEqual(report.field_accuracy, 21 / 22)
        self.assertEqual(report.evidence_verbatim_rate, 1.0)
        self.assertEqual(report.validation_catch_rate, 1.0)
        self.assertAlmostEqual(report.escalation_rate, 1 / 6)


if __name__ == "__main__":
    unittest.main()
