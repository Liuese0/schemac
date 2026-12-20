"""schemac: Zero-dependency multi-provider LLM JSON Schema compiler, verifier, and GBNF generator."""

from .gbnf import compile_gbnf
from .ir import SchemaMetrics, analyze_metrics, find_ref_cycles
from .lowering import CompileResult, StrippedConstraint, compile_schema
from .rules import SUPPORTED_TARGETS, CheckResult, Diagnostic, check_schema
from .validator import ValidationError, validate_instance, validate_manifest

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "SUPPORTED_TARGETS",
    "SchemaMetrics",
    "Diagnostic",
    "CheckResult",
    "StrippedConstraint",
    "CompileResult",
    "ValidationError",
    "analyze_metrics",
    "find_ref_cycles",
    "check_schema",
    "compile_schema",
    "compile_gbnf",
    "validate_instance",
    "validate_manifest",
]
