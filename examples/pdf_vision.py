"""Run a local vision model against an invoice PDF."""
import argparse
import json

from verity import Contract, Model, Workflow, load_document


class Invoice(Contract):
    invoice_number: str
    total_amount: float


def build_workflow(model_name: str) -> Workflow:
    workflow = Workflow("invoice_vision")
    model = Model("ollama/" + model_name)
    workflow.set_model("classification", model)
    workflow.set_model("extraction", model)
    workflow.add_document_class("invoice", description="Bill requesting payment")
    workflow.add_document_class("other", description="Any other document")
    workflow.add_fields("invoice", Invoice)
    workflow.set_vision(classification=True, extraction=True)
    # This demo checks text quotes but omits the separate semantic validator.
    workflow.set_stages(validation=False)
    return workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument("--model", required=True, help="Installed Ollama vision model tag")
    args = parser.parse_args()
    result = build_workflow(args.model).run_one(load_document(args.pdf))
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
