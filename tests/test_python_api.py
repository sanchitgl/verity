"""Tests for the code-first Python API and list fields."""
from __future__ import annotations

import sys
import unittest
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import Field

from verity import (
    WorkflowError,
    Contract,
    DocumentInput,
    DocumentType,
    Model,
    Stages,
    Workflow,
)
from verity.api import contract_fields
from verity.resolver import normalize


class FilingStatus(str, Enum):
    SINGLE = "single"
    JOINT = "married filing jointly"


class Dependent(Contract):
    name: str
    age: Optional[int] = None


class TaxForm(Contract):
    taxpayer_name: str = Field(description="The taxpayer full name.")
    tax_year: int
    filing_status: FilingStatus
    dependents: list[Dependent]
    aliases: list[str] = Field(default_factory=list)
    preparer: Optional[str] = None
    reference: str = Field(pattern=r"^TF-\d+$",
                           description="Tax form reference code.")


class MarriageCertificate(Contract):
    spouse_one: str
    spouse_two: str
    marriage_date: date


def fake_rules():
    classification = Model("fake", rules=[
        {"matches": ["You classify documents", "TAX FORM"],
         "response": {"document_class": "tax_form", "confidence": 0.95,
                      "rationale": "tax form heading"}}])
    extraction = Model("fake", rules=[
        {"matches": ["You extract structured fields", "TAX FORM"],
         "response": {"fields": {
             "taxpayer_name": {"value": "Vikram Rao",
                               "quote": "Taxpayer: Vikram Rao",
                               "page": 1, "confidence": 0.97},
             "tax_year": {"value": 2025, "quote": "Tax year: 2025",
                          "page": 1, "confidence": 0.97},
             "filing_status": {"value": "married filing jointly",
                               "quote": "Filing status: married filing jointly",
                               "page": 1, "confidence": 0.96},
             "dependents": {"value": [{"name": "Maya Rao", "age": 6}],
                            "quote": "Dependents: Maya Rao, age 6",
                            "page": 1, "confidence": 0.95},
             "aliases": {"value": ["V. Rao"], "quote": "Aliases: V. Rao",
                         "page": 1, "confidence": 0.9},
             "preparer": {"value": None, "quote": "", "page": None,
                          "confidence": 0},
             "reference": {"value": "TF-1042", "quote": "Reference: TF-1042",
                           "page": 1, "confidence": 0.97},
         }}}])
    validation = Model("fake", rules=[
        {"matches": ["You validate extracted fields"],
         "response": {"results": [
             {"field": name, "supported": True, "confidence": 0.97,
              "reason": "quote supports value"}
             for name in ("taxpayer_name", "tax_year", "filing_status",
                          "dependents", "aliases", "preparer",
                          "reference")]}}])
    return classification, extraction, validation


TAX_DOC = DocumentInput.from_text(
    "TAX FORM\nTaxpayer: Vikram Rao\nTax year: 2025\n"
    "Filing status: married filing jointly\n"
    "Dependents: Maya Rao, age 6\nAliases: V. Rao\nReference: TF-1042",
    doc_id="tax1")


def api_workflow(**overrides) -> Workflow:
    classification, extraction, validation = fake_rules()
    kwargs = {
        "name": "dependent_verification",
        "classes": [
            DocumentType("tax_form", "A tax return summary.", TaxForm,
                         authority=2),
            DocumentType("other", "Anything else.", authority=0),
        ],
        "classification": classification,
        "extraction": extraction,
        "validation": validation,
        "stages": Stages(orientation=False),
    }
    kwargs.update(overrides)
    return Workflow(**kwargs)


class ModelShorthandTests(unittest.TestCase):
    def test_ollama_shorthand(self):
        model = Model("ollama/llama3.2:1b")
        self.assertEqual(model.provider, "openai_compatible")
        self.assertEqual(model.model, "llama3.2:1b")
        self.assertEqual(model.base_url, "http://localhost:11434/v1")
        self.assertEqual(model.api_key_env, "")
        self.assertEqual(model.temperature, 0.0)

    def test_openai_shorthands(self):
        for name in ("gpt-4o", "gpt-4o-mini", "o3", "o4-mini"):
            model = Model(name)
            self.assertEqual(model.base_url, "https://api.openai.com/v1")
            self.assertEqual(model.api_key_env, "OPENAI_API_KEY")
            self.assertEqual(model.temperature, 0.0)

    def test_claude_shorthand_sends_no_temperature(self):
        model = Model("claude-sonnet-4-5")
        self.assertEqual(model.base_url, "https://api.anthropic.com/v1")
        self.assertEqual(model.api_key_env, "ANTHROPIC_API_KEY")
        self.assertIsNone(model.temperature)

    def test_overrides_win(self):
        model = Model("gpt-4o", base_url="https://gateway.example.com/v1",
                      api_key_env="GATEWAY_KEY", temperature=None,
                      structured_output="json_object", timeout_seconds=5)
        self.assertEqual(model.base_url, "https://gateway.example.com/v1")
        self.assertEqual(model.api_key_env, "GATEWAY_KEY")
        self.assertIsNone(model.temperature)
        self.assertEqual(model.structured_output, "json_object")
        self.assertEqual(model.timeout_seconds, 5)

    def test_keyword_only_decision_model(self):
        model = Model(provider="decision_http",
                      endpoint_url="https://decisions.example.com/validate")
        self.assertEqual(model.provider, "decision_http")

    def test_unknown_name_with_explicit_endpoint(self):
        model = Model("my-model",
                      base_url="https://gateway.example.com/v1",
                      api_key_env="GATEWAY_KEY")
        self.assertEqual(model.model, "my-model")
        self.assertEqual(model.provider, "openai_compatible")
        self.assertEqual(model.base_url, "https://gateway.example.com/v1")

    def test_unknown_shorthand_raises(self):
        with self.assertRaises(WorkflowError):
            Model("some-random-model")

    def test_model_object_accepted_for_stage(self):
        workflow = api_workflow(classification=Model("fake"))
        self.assertEqual(
            workflow._spec.models["classification"].provider, "fake")

    def test_shorthand_string_accepted_for_stage(self):
        workflow = api_workflow(classification="ollama/llama3.2:1b")
        self.assertEqual(
            workflow._spec.models["classification"].model, "llama3.2:1b")


class ContractConversionTests(unittest.TestCase):
    def test_field_types_and_metadata(self):
        fields = {item.name: item for item in contract_fields(TaxForm)}
        self.assertEqual(fields["taxpayer_name"].type, "string")
        self.assertEqual(fields["taxpayer_name"].description,
                         "The taxpayer full name.")
        self.assertTrue(fields["taxpayer_name"].required)
        self.assertEqual(fields["tax_year"].type, "integer")
        self.assertEqual(fields["filing_status"].type, "enum")
        self.assertEqual(fields["filing_status"].values,
                         ["single", "married filing jointly"])
        self.assertEqual(fields["reference"].pattern, r"^TF-\d+$")
        self.assertFalse(fields["preparer"].required)
        self.assertFalse(fields["aliases"].required)

    def test_list_fields(self):
        fields = {item.name: item for item in contract_fields(TaxForm)}
        dependents = fields["dependents"]
        self.assertEqual(dependents.type, "list")
        self.assertEqual([item.name for item in dependents.item_fields],
                         ["name", "age"])
        self.assertTrue(dependents.item_fields[0].required)
        self.assertFalse(dependents.item_fields[1].required)
        aliases = fields["aliases"]
        self.assertEqual(aliases.type, "list")
        self.assertEqual(aliases.item_type, "string")

    def test_unsupported_constraint_rejected_loudly(self):
        class Invoice(Contract):
            total: float = Field(ge=0)

        with self.assertRaises(WorkflowError):
            contract_fields(Invoice)

    def test_unsupported_type_rejected(self):
        class Odd(Contract):
            payload: dict

        with self.assertRaises(WorkflowError):
            contract_fields(Odd)


class WorkflowApiTests(unittest.TestCase):
    def test_documented_example_constructs(self):
        workflow = Workflow(
            name="dependent_verification",
            classes=[DocumentType(
                "marriage_certificate",
                "A government record of a marriage. It names both "
                "spouses and the date of marriage.",
                MarriageCertificate, authority=2)],
            classification=Model("ollama/llama3.2:1b"),
            extraction=Model("gpt-4o"),
            validation=Model("claude-sonnet-4-5"),
            stages=Stages(orientation=False))
        self.assertEqual(workflow._spec.name, "dependent_verification")
        self.assertEqual(
            workflow._spec.models["classification"].model, "llama3.2:1b")
        self.assertEqual(
            workflow._spec.models["extraction"].api_key_env,
            "OPENAI_API_KEY")
        self.assertIsNone(
            workflow._spec.models["validation"].temperature)
        self.assertFalse(workflow._spec.stages.orientation)
        field_names = [item.name
                       for item in workflow._spec.classes[0].fields]
        self.assertEqual(field_names,
                         ["spouse_one", "spouse_two", "marriage_date"])

    def test_no_config_file_surface(self):
        self.assertFalse(hasattr(Workflow, "from_toml"))
        import verity
        for name in ("WorkflowConfig", "ModelConfig", "FieldConfig",
                     "DocumentClass", "StageConfig", "ConfigError"):
            self.assertNotIn(name, verity.__all__)
            self.assertFalse(hasattr(verity, name))

    def test_positional_config_rejected(self):
        with self.assertRaises(TypeError):
            Workflow(api_workflow()._spec)

    def test_end_to_end_fake_run_finalizes_with_evidence(self):
        result = api_workflow().run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        document = result.documents[0]
        self.assertEqual(document.document_class, "tax_form")
        dependents = document.fields["dependents"]
        self.assertEqual(dependents.value, [{"name": "Maya Rao", "age": 6}])
        self.assertTrue(dependents.evidence.verbatim)
        self.assertTrue(dependents.validation.supported)
        self.assertEqual(document.fields["aliases"].value, ["V. Rao"])
        self.assertEqual(document.fields["preparer"].status, "accepted")
        self.assertEqual(result.resolved_fields["dependents"].value,
                         [{"name": "Maya Rao", "age": 6}])
        self.assertEqual(result.model_calls["classification"], 1)
        self.assertEqual(result.model_calls["extraction"], 1)
        self.assertEqual(result.model_calls["validation"], 1)

    def test_disabled_stage_makes_zero_calls_via_api(self):
        workflow = api_workflow(
            stages=Stages(orientation=False, validation=False),
            validation=None)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["validation"], 0)
        self.assertEqual(result.model_calls["orientation"], 0)
        self.assertIn("validation", result.stages_skipped)
        self.assertNotIn("validation", workflow.providers)

    def test_thresholds_and_fixed_class_via_api(self):
        classification, extraction, validation = fake_rules()
        workflow = Workflow(
            name="fixed",
            classes=[DocumentType("tax_form", "A tax return summary.",
                                  TaxForm, authority=2)],
            extraction=extraction,
            validation=validation,
            stages=Stages(classification=False),
            fixed_class="tax_form",
            thresholds={"classification_min_confidence": 0.5})
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["classification"], 0)
        self.assertEqual(
            workflow._spec.thresholds.classification_min_confidence, 0.5)


class ListFieldPipelineTests(unittest.TestCase):
    def test_empty_required_list_routes_to_review(self):
        classification, extraction, validation = fake_rules()
        rules = extraction.rules[0].response
        rules["fields"]["dependents"] = {
            "value": [], "quote": "", "page": None, "confidence": 0}
        extraction = Model("fake", rules=[
            {"matches": ["You extract structured fields", "TAX FORM"],
             "response": rules}])
        workflow = api_workflow(extraction=extraction)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "human_review")
        self.assertEqual(
            result.documents[0].fields["dependents"].status, "missing")

    def test_resolver_normalizes_lists_and_objects(self):
        self.assertEqual(normalize([{"name": " Maya  Rao ", "age": 6}]),
                         ((("age", 6), ("name", "maya rao")),))
        self.assertEqual(normalize(["A", "b"]), ("a", "b"))




def builder_workflow() -> Workflow:
    classification, extraction, validation = fake_rules()
    workflow = Workflow("dependent_verification")
    # Step 1: models, one per stage, each set separately.
    workflow.set_model("classification", classification)
    workflow.set_model("extraction", extraction)
    workflow.set_model("validation", validation)
    # Step 2: classification document classes, one at a time.
    workflow.add_document_class(
        "tax_form", description="A tax return summary.", authority=2)
    workflow.add_document_class(
        "other", description="Anything else.", authority=0)
    # Step 3: extraction fields per document class.
    workflow.add_fields("tax_form", TaxForm)
    # Step 4: stages and options.
    workflow.set_stages(orientation=False)
    return workflow


class BuilderTests(unittest.TestCase):
    def test_builder_end_to_end_fake_run(self):
        workflow = builder_workflow()
        self.assertFalse(workflow.is_ready)
        self.assertIs(workflow.validate(), workflow)
        self.assertTrue(workflow.is_ready)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.documents[0].document_class, "tax_form")
        self.assertTrue(
            result.documents[0].fields["dependents"].evidence.verbatim)
        self.assertEqual(result.model_calls["orientation"], 0)

    def test_inspectable_state_and_repr(self):
        workflow = builder_workflow()
        self.assertEqual(sorted(workflow.models),
                         ["classification", "extraction", "validation"])
        classes = workflow.document_classes
        self.assertEqual([item.name for item in classes],
                         ["tax_form", "other"])
        self.assertIn("taxpayer_name", classes[0].field_names)
        self.assertEqual(classes[1].field_names, [])
        self.assertFalse(workflow.stages.orientation)
        self.assertIn("Step 1 models:", workflow.summary())
        self.assertIn("Step 5 validated: not yet", workflow.summary())
        self.assertIn("ready=False", repr(workflow))
        workflow.validate()
        self.assertIn("ready=True", repr(workflow))

    def test_chaining_and_set_models_and_default(self):
        classification, extraction, validation = fake_rules()
        workflow = Workflow("chained")
        returned = (workflow
                    .set_models(classification=classification,
                                extraction=extraction)
                    .set_default_model(validation)
                    .add_document_class("tax_form",
                                        description="A tax form.",
                                        authority=2)
                    .add_fields("tax_form", TaxForm)
                    .set_stages(orientation=False))
        self.assertIs(returned, workflow)
        self.assertIn("default", workflow.models)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["validation"], 1)

    def test_inline_fields_with_metadata(self):
        workflow = Workflow("inline")
        classification, extraction, validation = fake_rules()
        workflow.set_models(classification=classification,
                            extraction=extraction,
                            validation=validation)
        workflow.add_document_class("tax_form", description="A tax form.",
                                    authority=2)
        workflow.add_fields(
            "tax_form",
            taxpayer_name=(str, Field(description="The taxpayer full name.")),
            tax_year=int,
            filing_status=FilingStatus,
            dependents=list[Dependent],
            aliases=list[str],
            preparer=Optional[str],
            reference=(str, Field(pattern=r"^TF-\d+$",
                                  description="Tax form reference code.")))
        workflow.set_stages(orientation=False)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        fields = {item.name: item
                  for item in workflow.document_classes[0].fields}
        self.assertTrue(fields["taxpayer_name"].required)
        self.assertFalse(fields["preparer"].required)
        self.assertEqual(fields["dependents"].type, "list")

    def test_add_field_singular_and_add_rule(self):
        workflow = Workflow("singular")
        workflow.add_document_class("passport", description="A passport.",
                                    authority=3)
        workflow.add_field("passport", "date_of_birth", date,
                           description="The holder date of birth.")
        workflow.add_field("passport", "expiry_date", date)
        workflow.add_rule("passport", "date_of_birth", "expiry_date")
        setup = workflow.document_classes[0]
        self.assertEqual(setup.field_names,
                         ["date_of_birth", "expiry_date"])
        self.assertEqual(setup.rules[0].field, "date_of_birth")
        self.assertEqual(setup.rules[0].other, "expiry_date")

    def test_threshold_aliases_and_evidence(self):
        workflow = builder_workflow()
        workflow.set_thresholds(classification=0.7, extraction=0.6,
                                validation=0.8, orientation=0.5)
        self.assertEqual(
            workflow.thresholds.classification_min_confidence, 0.7)
        self.assertEqual(workflow.thresholds.field_min_confidence, 0.6)
        self.assertEqual(
            workflow.thresholds.validation_min_confidence, 0.8)
        workflow.set_evidence(require_verbatim=False)
        self.assertFalse(workflow.evidence.require_verbatim)
        with self.assertRaises(WorkflowError) as ctx:
            workflow.set_thresholds(nonsense=0.5)
        self.assertIn("Step 4", str(ctx.exception))
        self.assertIn("classification", str(ctx.exception))

    def test_setup_change_after_validate_marks_not_ready(self):
        workflow = builder_workflow().validate()
        self.assertTrue(workflow.is_ready)
        workflow.set_stages(validation=False)
        self.assertFalse(workflow.is_ready)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.model_calls["validation"], 0)
        self.assertIn("validation", result.stages_skipped)

    def test_run_before_models_set_names_step_one(self):
        workflow = Workflow("empty")
        with self.assertRaises(WorkflowError) as ctx:
            workflow.run([TAX_DOC])
        message = str(ctx.exception)
        self.assertIn("Step 1 incomplete: no model set for extraction",
                      message)
        self.assertIn("workflow.set_model('extraction', Model(...))",
                      message)
        self.assertIn("Step 2 incomplete", message)

    def test_unknown_stage_in_set_model_lists_valid_stages(self):
        workflow = Workflow("x")
        with self.assertRaises(WorkflowError) as ctx:
            workflow.set_model("evidence_verification", Model("fake"))
        message = str(ctx.exception)
        self.assertIn("Step 1", message)
        self.assertIn("classification", message)
        self.assertIn("deterministic", message)
        with self.assertRaises(WorkflowError):
            workflow.set_stages(nonsense=True)

    def test_fields_for_unknown_class_names_step_two(self):
        workflow = Workflow("x")
        with self.assertRaises(WorkflowError) as ctx:
            workflow.add_fields("tax_form", TaxForm)
        message = str(ctx.exception)
        self.assertIn("Step 3", message)
        self.assertIn("add_document_class('tax_form'", message)

    def test_duplicate_class_and_duplicate_fields(self):
        workflow = builder_workflow()
        with self.assertRaises(WorkflowError) as ctx:
            workflow.add_document_class("tax_form", description="Again.")
        self.assertIn("Step 2", str(ctx.exception))
        self.assertIn("already added", str(ctx.exception))
        with self.assertRaises(WorkflowError) as ctx:
            workflow.add_fields("tax_form", taxpayer_name=str)
        self.assertIn("Step 3", str(ctx.exception))
        self.assertIn("already added", str(ctx.exception))

    def test_extraction_enabled_with_no_fields_names_step_three(self):
        classification, extraction, validation = fake_rules()
        workflow = Workflow("nofields")
        workflow.set_models(classification=classification,
                            extraction=extraction,
                            validation=validation)
        workflow.add_document_class("tax_form", description="A tax form.")
        with self.assertRaises(WorkflowError) as ctx:
            workflow.validate()
        self.assertIn("Step 3 incomplete", str(ctx.exception))
        self.assertIn("add_fields", str(ctx.exception))

    def test_stage_dependency_errors_name_step_four(self):
        workflow = builder_workflow()
        workflow.set_stages(classification=False)
        with self.assertRaises(WorkflowError) as ctx:
            workflow.validate()
        self.assertIn("Step 4", str(ctx.exception))
        self.assertIn("set_fixed_class", str(ctx.exception))
        workflow.set_fixed_class("tax_form")
        workflow.validate()
        self.assertTrue(workflow.is_ready)

    def test_fixed_class_builder_flow_zero_classification_calls(self):
        classification, extraction, validation = fake_rules()
        workflow = Workflow("fixed")
        workflow.set_model("extraction", extraction)
        workflow.set_model("validation", validation)
        workflow.add_document_class("tax_form", description="A tax form.",
                                    authority=2)
        workflow.add_fields("tax_form", TaxForm)
        workflow.set_stages(classification=False)
        workflow.set_fixed_class("tax_form")
        workflow.set_thresholds(classification=0.5)
        result = workflow.run([TAX_DOC])
        self.assertEqual(result.status, "finalize")
        self.assertEqual(result.model_calls["classification"], 0)
        self.assertNotIn("classification", workflow.providers)

if __name__ == "__main__":
    unittest.main()
