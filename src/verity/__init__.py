"""Verity: reliability-first document intelligence.

Code first: declare extraction fields as a Contract class, bind
contracts to document types, pick a model per stage, toggle each
workflow stage, and get classified, extracted, evidence verified,
validated, conflict resolved JSON back, with human review routing
for anything uncertain. A TOML config file is the deployment
layer over the same validated workflow. Every stage input and
output is a Pydantic model. See docs/PYTHON_API.md and
docs/CONFIGURATION.md.
"""
from .api import Contract, DocumentClassSpec, DocumentType, Model, Stages
from .config import (
    ConfigError,
    CrossFieldRule,
    DocumentClass,
    EvidenceConfig,
    FakeRule,
    FieldConfig,
    ModelConfig,
    ResolverConfig,
    Stage,
    StageConfig,
    ThresholdConfig,
    WorkflowConfig,
    register_provider,
)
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
    "Contract",
    "ChatProvider",
    "ClassificationResult",
    "ConfigError",
    "ConflictResolver",
    "CrossFieldRule",
    "DecisionHttpProvider",
    "DecisionProvider",
    "DecisionResult",
    "DeterministicResolver",
    "DocumentClass",
    "DocumentClassSpec",
    "DocumentType",
    "DocumentInput",
    "DocumentResult",
    "EvalReport",
    "EvidenceConfig",
    "FakeProvider",
    "FakeRule",
    "FieldConfig",
    "FieldResult",
    "Message",
    "Model",
    "ModelConfig",
    "OpenAICompatibleProvider",
    "OrientationDecision",
    "Page",
    "Parser",
    "ProviderError",
    "ProviderResponse",
    "ResolvedField",
    "ResolverConfig",
    "Stage",
    "Stages",
    "StageConfig",
    "TextFileParser",
    "ThresholdConfig",
    "Workflow",
    "WorkflowConfig",
    "WorkflowResult",
    "__version__",
    "build_provider",
    "load_document",
    "register_provider",
    "run_evals",
]
