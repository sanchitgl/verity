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
    ConfigError,
    Contract,
    DocumentInput,
    DocumentType,
    Model,
    Stages,
    Workflow,
    WorkflowConfig,
)
from verity.api import contract_fields
from verity.config import ModelConfig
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
        with self.assertRaises(ConfigError):
            Model("some-random-model")

    def test_model_config_accepted_directly(self):
        config = ModelConfig(provider="fake", model="fake")
        workflow = api_workflow(classification=config)
        self.assertEqual(
            workflow.config.models["classification"].provider, "fake")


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

        with self.assertRaises(ConfigError):
            contract_fields(Invoice)

    def test_unsupported_type_rejected(self):
        class Odd(Contract):
            payload: dict

        with self.assertRaises(ConfigError):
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
        self.assertEqual(workflow.config.name, "dependent_verification")
        self.assertEqual(
            workflow.config.models["classification"].model, "llama3.2:1b")
        self.assertEqual(
            workflow.config.models["extraction"].api_key_env,
            "OPENAI_API_KEY")
        self.assertIsNone(
            workflow.config.models["validation"].temperature)
        self.assertFalse(workflow.config.stages.orientation)
        field_names = [item.name
                       for item in workflow.config.classes[0].fields]
        self.assertEqual(field_names,
                         ["spouse_one", "spouse_two", "marriage_date"])

    def test_api_and_config_paths_agree(self):
        workflow = api_workflow()
        again = WorkflowConfig.from_dict(
            workflow.config.model_dump(mode="json"))
        self.assertEqual(again.model_dump(mode="json"),
                         workflow.config.model_dump(mode="json"))
        # The config object path still constructs the same workflow.
        self.assertEqual(Workflow(again).config.name,
                         workflow.config.name)

    def test_config_and_kwargs_together_rejected(self):
        with self.assertRaises(ConfigError):
            Workflow(api_workflow().config, classes=[])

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
            workflow.config.thresholds.classification_min_confidence, 0.5)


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


if __name__ == "__main__":
    unittest.main()
