"""Offline checks for additional source readings and count reconciliation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verity import Contract, DocumentInput, Model, Workflow, WorkflowError


class Receipt(Contract):
    items: list[str]
    row_count: int
    reference: str | None = None


TEXT = "Rows: 2\nTea, Tea\nRef: A1"
DOC = DocumentInput.from_text(TEXT)
INVENTORY = {"passages": [{"page": 1, "quote": TEXT}]}


def field(value, quote):
    return {"value": value, "quote": quote, "confidence": .96,
            "page": 1 if quote else None}


def answer(items=("Tea", "Tea"), ref="A1"):
    return {"fields": {"items": field(list(items), "Tea, Tea"),
                       "row_count": field(2, "Rows: 2"),
                       "reference": field(ref, "Ref: A1" if ref else "")}}


def fake(*pairs):
    return Model("fake", rules=[{"matches": [prompt], "response": response}
                                for prompt, response in pairs])


def receipt(primary=None):
    workflow = Workflow("receipts")
    workflow.add_document_class("receipt", description="Cafe receipt")
    workflow.add_fields("receipt", Receipt)
    workflow.set_model("extraction", fake(("You extract", primary or answer())))
    workflow.set_fixed_class("receipt")
    workflow.set_stages(classification=False, orientation=False, validation=False)
    return workflow


def blind(response):
    return fake(("Blind verification", response))


def mapper(inventory=INVENTORY, response=None):
    return fake(("Inventory the document", inventory),
                ("Map the passage inventory", response or answer()))


class ReadingTests(unittest.TestCase):
    def test_default_and_disable(self):
        w = receipt().set_dual_path(mapper()).set_blind_verification(blind(answer()))
        w.set_dual_path(None).set_blind_verification(None)
        r = w.run_one(DOC)
        self.assertEqual(r.status, "finalize")
        self.assertEqual(r.model_calls["extraction"], 1)
        self.assertEqual(r.documents[0].fields["items"].readings, {})

    def test_independent_prompts_and_retained_evidence(self):
        w = receipt(answer(ref="PRIMARY_ONLY")).set_blind_verification(blind(answer()))
        w.set_dual_path(mapper())
        r = w.run_one(DOC)
        self.assertEqual(r.status, "human_review")
        self.assertEqual(r.model_calls["extraction"], 4)
        f = r.documents[0].fields["reference"]
        self.assertEqual(f.value, "PRIMARY_ONLY")
        self.assertEqual(set(f.readings), {"blind", "mapper"})
        self.assertTrue(f.readings["blind"].evidence.verbatim)
        for reader in w._readers.values():
            self.assertNotIn("PRIMARY_ONLY", str(reader.calls))
        self.assertNotIn("row_count", str(w._readers["mapper"].calls[0]))
        self.assertEqual([a.prompt_version.split("-v1/")[0] for a in r.audit
                          if "-v1/" in a.prompt_version], ["blind", "inventory", "mapper"])

    def test_agreement(self):
        w = receipt().set_dual_path(mapper()).set_blind_verification(blind(answer()))
        self.assertEqual(w.run_one(DOC).status, "finalize")

    def test_optional_omission(self):
        r = receipt(answer(ref=None)).set_dual_path(mapper()).run_one(DOC)
        self.assertEqual(r.status, "human_review")
        self.assertIn("possible omission", str(r.reasons))
        self.assertEqual(r.documents[0].fields["reference"].status, "rejected")

    def test_independent_absence(self):
        r = receipt().set_blind_verification(blind(answer(ref=None))).run_one(DOC)
        self.assertIn("found no value", str(r.reasons))

    def test_duplicate_rows_are_counted(self):
        r = receipt(answer(("Tea",))).set_dual_path(mapper()).run_one(DOC)
        self.assertIn("list length mismatch", str(r.reasons))

    def test_missing_row_even_if_both_agree(self):
        short = answer(("Tea",))
        w = receipt(short).set_blind_verification(blind(short))
        w.set_expected_count("receipt", "items", "row_count")
        r = w.run_one(DOC)
        self.assertIn("expected 2 items, extracted 1", str(r.reasons))
        self.assertEqual(r.model_calls["extraction"], 2)
        w.set_expected_count("receipt", "items", None)
        self.assertEqual(w.run_one(DOC).status, "finalize")

    def test_fixed_count(self):
        w = receipt().set_expected_count("receipt", "items", 3)
        self.assertEqual(w.run_one(DOC).status, "human_review")
        w.set_expected_count("receipt", "items", 2)
        self.assertEqual(w.run_one(DOC).status, "finalize")

    def test_bad_inventory_stops_mapping(self):
        for page, quote in ((2, TEXT), (1, "never printed")):
            bad = {"passages": [{"page": page, "quote": quote}]}
            r = receipt().set_dual_path(mapper(bad)).run_one(DOC)
            self.assertEqual(r.status, "human_review")
            self.assertEqual(r.model_calls["extraction"], 2)
            self.assertIn("unverified inventory", str(r.reasons))

    def test_mapper_cannot_quote_outside_inventory(self):
        partial = {"passages": [{"page": 1, "quote": "Rows: 2"}]}
        w = receipt().set_dual_path(mapper(partial))
        r = w.run_one(DOC)
        self.assertIn("outside inventory", str(r.reasons))
        self.assertNotIn("Ref: A1", str(w._readers["mapper"].calls[1]))

    def test_low_confidence_or_wrong_page(self):
        for update in ({"confidence": .01}, {"page": 2}):
            second = answer()
            second["fields"]["reference"].update(update)
            r = receipt().set_blind_verification(blind(second)).run_one(DOC)
            self.assertEqual(r.status, "human_review")

    def test_malformed_reader_fails_after_one_retry(self):
        r = receipt().set_blind_verification(blind({})).run_one(DOC)
        self.assertEqual(r.model_calls["extraction"], 3)
        self.assertEqual(r.status, "human_review")

    def test_invalid_configuration(self):
        for count in (True, -1, "missing", "reference", 1.2):
            with self.assertRaises(WorkflowError):
                receipt().set_expected_count("receipt", "items", count)
        with self.assertRaises(WorkflowError):
            receipt().set_expected_count("receipt", "row_count", 2)
        with self.assertRaises(WorkflowError):
            receipt().set_dual_path(mapper()).set_stages(evidence_verification=False).validate()

    def test_reader_provider_failure(self):
        w = receipt().set_blind_verification(fake(("unmatched", answer())))
        r = w.run_one(DOC)
        self.assertEqual(r.status, "human_review")
        self.assertEqual(r.model_calls["extraction"], 2)
        self.assertIn("blind provider failed", [a.decision for a in r.audit])

    def test_verdicts_cannot_erase_disagreement(self):
        w = receipt().set_blind_verification(blind(answer(ref=None)))
        w.set_stages(validation=True)
        w.set_model("validation", fake(("You validate", {"results": [
            {"field": f, "supported": True, "confidence": .99}
            for f in Receipt.model_fields]})))
        r = w.run_one(DOC)
        self.assertEqual(r.status, "human_review")
        self.assertTrue(r.documents[0].fields["reference"].validation.supported)

    def test_duplicate_verdicts(self):
        for supported in (True, False):
            verdicts = [{"field": f, "supported": True, "confidence": .99}
                        for f in Receipt.model_fields]
            verdicts[0]["supported"] = supported
            verdicts.append(dict(verdicts[0], supported=not supported))
            w = receipt().set_stages(validation=True)
            w.set_model("validation", fake(("You validate", {"results": verdicts})))
            r = w.run_one(DOC)
            self.assertEqual(r.status, "human_review")
            self.assertIn("duplicate validation result", str(r.reasons))

    def test_required_missing_with_quote_checks_disabled(self):
        missing = answer()
        missing["fields"]["row_count"] = field(None, "")
        r = receipt(missing).set_stages(evidence_verification=False).run_one(DOC)
        self.assertEqual(r.status, "human_review")
        self.assertIn("required field row_count", str(r.reasons))

    def test_decision_only_model_rejected(self):
        with self.assertRaises(WorkflowError):
            receipt().set_blind_verification(Model("jev-1.16.0")).validate()

    def test_missing_count_does_not_mean_zero(self):
        missing = answer()
        missing["fields"]["row_count"] = field(None, "")
        w = receipt(missing).set_expected_count("receipt", "items", "row_count")
        self.assertIn("invalid expected count", str(w.run_one(DOC).reasons))


class CombinedReviewTests(unittest.TestCase):
    def workflow(self, primary, second, mapped, inventory=INVENTORY):
        w = receipt(primary).set_blind_verification(blind(second))
        w.set_dual_path(mapper(inventory, mapped))
        w.set_expected_count("receipt", "items", "row_count")
        w.set_field_thresholds("receipt", "items", extraction=.95)
        return w

    def test_limits_apply_to_each_reader(self):
        for position in range(3):
            with self.subTest(position=position):
                readings = [answer() for _ in range(3)]
                readings[position]["fields"]["items"]["confidence"] = .94
                w = self.workflow(*readings)
                result = w.run_one(DOC)
                self.assertEqual(result.status, "human_review")
                self.assertEqual(result.documents[0].fields["items"].status, "rejected")
                w.set_field_thresholds("receipt", "items", extraction=.94)
                self.assertEqual(w.run_one(DOC).status, "finalize")

    def test_optional_absence_and_disagreement(self):
        absent = answer(ref=None)
        w = self.workflow(absent, absent, absent)
        self.assertEqual(w.run_one(DOC).status, "finalize")
        w.set_blind_verification(blind(answer()))
        result = w.run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertIn("possible omission", str(result.reasons))

    def test_missing_count_blocks_agreement(self):
        missing = answer()
        missing["fields"]["row_count"] = field(None, "")
        result = self.workflow(missing, missing, missing).run_one(DOC)
        self.assertEqual(result.status, "human_review")
        self.assertIn("invalid expected count", str(result.reasons))
        self.assertEqual(str(result.reasons).count("required field row_count"), 1)

    def test_matching_length_can_hide_a_substituted_row(self):
        # Known limitation. Both extra readings repeat a duplicate Tea for Cake.
        text = TEXT.replace("Tea, Tea", "Tea, Cake")
        inventory = {"passages": [{"page": 1, "quote": text}]}
        wrong = answer()
        wrong["fields"]["items"]["quote"] = "Tea, Cake"
        w = self.workflow(wrong, wrong, wrong, inventory)
        doc = DocumentInput.from_text(text)
        result = w.run_one(doc)
        self.assertEqual(result.status, "finalize")
        self.assertNotEqual(result.documents[0].fields["items"].value, ["Tea", "Cake"])
        corrected = answer(("Tea", "Cake"))
        corrected["fields"]["items"]["quote"] = "Tea, Cake"
        w.set_blind_verification(blind(corrected))
        self.assertEqual(w.run_one(doc).status, "human_review")

    def test_ambiguous_validator_despite_unanimous_readings(self):
        for first in (False, True):
            w = self.workflow(answer(), answer(), answer())
            w.set_field_thresholds("receipt", "items", extraction=.95, validation=.98)
            w.set_stages(validation=True)
            verdicts = [{"field": key, "supported": True, "confidence": .99}
                        for key in Receipt.model_fields]
            verdicts[0]["supported"] = first
            verdicts.append(dict(verdicts[0], supported=not first))
            w.set_model("validation", fake(("You validate", {"results": verdicts})))
            result = w.run_one(DOC)
            self.assertEqual(result.status, "human_review")
            self.assertEqual(str(result.reasons).count("duplicate validation result"), 1)
