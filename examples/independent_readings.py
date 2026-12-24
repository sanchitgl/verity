"""Offline demonstration. Both readers miss the same duplicate item."""
from verity import Contract, DocumentInput, Model, Workflow


class Receipt(Contract):
    row_count: int
    items: list[str]


def main():
    document = DocumentInput.from_text("Rows: 2\nTea, Tea")
    short = {"fields": {
        "row_count": {"value": 2, "quote": "Rows: 2", "page": 1, "confidence": .99},
        "items": {"value": ["Tea"], "quote": "Tea", "page": 1, "confidence": .99},
    }}
    model = Model("fake", rules=[
        {"matches": ["Inventory the document"], "response": {"passages": [
            {"page": 1, "quote": "Rows: 2"}, {"page": 1, "quote": "Tea, Tea"}]}},
        {"matches": ["You extract structured fields"], "response": short},
    ])
    w = Workflow("receipt_check")
    w.add_document_class("receipt", description="Receipt with a printed count")
    w.add_fields("receipt", Receipt)
    w.set_fixed_class("receipt")
    w.set_stages(orientation=False, classification=False, validation=False)
    w.set_model("extraction", model)
    w.set_blind_verification(model)
    w.set_dual_path(mapper=model)
    before = w.run_one(document)
    w.set_expected_count("receipt", "items", "row_count")
    after = w.run_one(document)
    for label, result in [("readings", before), ("with count", after)]:
        print(label, result.status, result.model_calls["extraction"], result.reasons)
    assert before.status == "finalize"
    assert after.status == "human_review"
    assert before.model_calls == after.model_calls


if __name__ == "__main__":
    main()
