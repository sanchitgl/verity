"""Verity: reliability-first document intelligence.

Configuration is step by step in code: set a model for each
stage, add document classes for classification, add extraction
fields to each class, set stage toggles and options, then
validate and run. In return you get classified, extracted,
evidence verified, validated, conflict resolved JSON, with human
review routing for anything uncertain. Every stage input and
output is a Pydantic model. See docs/PYTHON_API.md.
"""
from ._spec import (
    CrossFieldRule,
    EvidenceOptions,
    FakeRule,
    ResolverOptions,
    Stage,
    Thresholds,
    WorkflowError,
    register_provider,
)
from .api import (Contract, DocumentClassSetup, DocumentType,
                  FieldSetup, Model, Stages)
from .documents import DocumentInput, Page, Parser, TextFileParser, load_document
from .evaluation import EvalReport, run_evals
from .providers import (
    ChatProvider,
    DecisionHttpProvider,
    DecisionProvider,
    DecisionResult,
    FakeProvider,
    Message,
    OpenAICompatibleProvider,
    ProviderError,
    ProviderResponse,
    build_provider,
)
from .resolver import ConflictResolver, DeterministicResolver
from .results import (
    AuditEntry,
    ClassificationResult,
    DocumentResult,
    FieldResult,
    OrientationDecision,
    ResolvedField,
    WorkflowResult,
)
from .workflow import Workflow

__version__ = "0.1.0"

__all__ = [
    "AuditEntry",
    "ChatProvider",
    "ClassificationResult",
    "ConflictResolver",
    "Contract",
    "CrossFieldRule",
    "DecisionHttpProvider",
    "DecisionProvider",
    "DecisionResult",
    "DeterministicResolver",
    "DocumentClassSetup",
    "DocumentInput",
    "DocumentResult",
    "DocumentType",
    "EvalReport",
    "FieldSetup",
    "EvidenceOptions",
    "FakeProvider",
    "FakeRule",
    "FieldResult",
    "Message",
    "Model",
    "OpenAICompatibleProvider",
    "OrientationDecision",
    "Page",
    "Parser",
    "ProviderError",
    "ProviderResponse",
    "ResolvedField",
    "ResolverOptions",
    "Stage",
    "Stages",
    "TextFileParser",
    "Thresholds",
    "Workflow",
    "WorkflowError",
    "WorkflowResult",
    "__version__",
    "build_provider",
    "load_document",
    "register_provider",
    "run_evals",
]
