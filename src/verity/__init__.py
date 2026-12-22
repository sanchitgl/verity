"""Verity: reliability-first configurable document intelligence.

Define document classes and extraction fields in one TOML config,
toggle each workflow stage, plug in a model per stage, and get
classified, extracted, evidence verified, validated, conflict
resolved JSON back, with human review routing for anything
uncertain. Every stage input and output is a Pydantic model.
See docs/CONFIGURATION.md.
"""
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
    "DocumentInput",
    "DocumentResult",
    "EvalReport",
    "EvidenceConfig",
    "FakeProvider",
    "FakeRule",
    "FieldConfig",
    "FieldResult",
    "Message",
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
