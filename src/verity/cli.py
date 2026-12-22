"""Command line entry point.

Validate a config, run documents through a workflow, or run a
gold-set evaluation, all from the config file:

    verity validate-config workflow.toml
    verity run workflow.toml certificate.txt
    verity eval workflow.toml dataset/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import MODEL_STAGES, ConfigError, WorkflowConfig
from .documents import ParserRequiredError, load_document
from .evaluation import run_evals
from .workflow import Workflow


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verity",
        description="Reliability-first configurable document intelligence.")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config", help="check a config file")
    validate.add_argument("config")

    run = sub.add_parser("run", help="run documents through a workflow")
    run.add_argument("config")
    run.add_argument("documents", nargs="+",
                     help="text documents; PDFs need a parser plugin in code")

    evaluate = sub.add_parser("eval", help="run a gold-set evaluation")
    evaluate.add_argument("config")
    evaluate.add_argument("dataset", help="folder with a cases.json manifest")
    evaluate.add_argument("--json", action="store_true",
                          help="print the full report as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = WorkflowConfig.from_toml(args.config)
        if args.command == "validate-config":
            enabled = [stage.value for stage in config.stages.enabled_stages()]
            disabled = [stage.value for stage in config.stages.disabled_stages()]
            models = ", ".join(
                f"{stage.value}={config.model_for(stage).provider}"
                f"({config.model_for(stage).model or 'default'})"
                for stage in MODEL_STAGES if config.stages.enabled(stage))
            print(f"config ok: workflow {config.name!r}, "
                  f"{len(config.classes)} document classes")
            print(f"stages enabled: {', '.join(enabled)}")
            print(f"stages disabled (zero model calls): "
                  f"{', '.join(disabled) or 'none'}")
            print(f"models: {models}")
            return 0
        workflow = Workflow(config)
        if args.command == "run":
            documents = [load_document(Path(item)) for item in args.documents]
            result = workflow.run(documents)
            print(json.dumps(result.to_dict(), indent=2, default=str))
            return 0 if result.status == "finalize" else 2
        report = run_evals(workflow, args.dataset)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, default=str))
        else:
            print(report.summary())
            for item in report.results:
                mark = "ok" if item.predicted_class == item.expected_class else "MISS"
                print(f"  {item.case_id}: {mark} class={item.predicted_class} "
                      f"status={item.status}")
        return 0
    except (ConfigError, ParserRequiredError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
