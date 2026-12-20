"""Static dialect rules for OpenAI, Anthropic, Gemini, Portable, and GBNF targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Set

from .ir import SchemaMetrics, analyze_metrics, resolve_local_ref

SUPPORTED_TARGETS = ("openai", "anthropic", "gemini", "portable", "gbnf")

# Documented 2026 provider hard limits & silently ignored keywords
ANTHROPIC_MAX_OPTIONAL_PARAMS = 24
ANTHROPIC_MAX_UNION_PARAMS = 16
PORTABLE_MAX_DEPTH = 5

ANTHROPIC_UNSUPPORTED_KEYWORDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "maxItems",
    "uniqueItems",
    "not",
)

GEMINI_SILENTLY_IGNORED_KEYWORDS = (
    "const",
    "pattern",
    "minLength",
    "maxLength",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "not",
)

OPENAI_UNSUPPORTED_STRICT_KEYWORDS = (
    "uniqueItems",
    "not",
    "patternProperties",
    "dependentRequired",
)

GBNF_NOT_ENFORCED_KEYWORDS = (
    "pattern",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "uniqueItems",
    "not",
)

ANTHROPIC_RISKY_FIELD_NAMES = {"reasoning", "thinking"}


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str  # "error" | "warning"
    target: str
    path: str
    message: str
    hint: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "target": self.target,
            "path": self.path,
            "message": self.message,
            "hint": self.hint,
        }


@dataclass
class CheckResult:
    metrics: SchemaMetrics
    targets: List[str]
    diagnostics: List[Diagnostic]

    @property
    def has_errors(self) -> bool:
        return any(d.severity == "error" for d in self.diagnostics)

    @property
    def has_warnings(self) -> bool:
        return any(d.severity == "warning" for d in self.diagnostics)

    def by_target(self, target: str) -> List[Diagnostic]:
        return [d for d in self.diagnostics if d.target == target]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "targets": self.targets,
            "ok": not self.has_errors,
            "metrics": {
                "max_depth": self.metrics.max_depth,
                "total_properties": self.metrics.total_properties,
                "optional_params": self.metrics.optional_params,
                "union_params": self.metrics.union_params,
                "ref_count": self.metrics.ref_count,
                "cyclic_refs": self.metrics.cyclic_refs,
            },
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def check_schema(
    schema: Dict[str, Any],
    targets: Sequence[str] = ("openai", "anthropic", "gemini"),
) -> CheckResult:
    """Statically verify a JSON Schema against one or more LLM provider dialects."""
    target_list = list(targets)
    if not target_list:
        raise ValueError(f"At least one target is required. Choose from: {', '.join(SUPPORTED_TARGETS)}")
    for t in target_list:
        if t not in SUPPORTED_TARGETS:
            raise ValueError(f"Unknown target '{t}'. Choose from: {', '.join(SUPPORTED_TARGETS)}")

    metrics = analyze_metrics(schema)
    diags: List[Diagnostic] = []

    for target in target_list:
        _check_target(schema, target, metrics, diags)

    return CheckResult(metrics=metrics, targets=target_list, diagnostics=diags)


def _check_target(
    root: Dict[str, Any],
    target: str,
    metrics: SchemaMetrics,
    diags: List[Diagnostic],
) -> None:
    # 1. Unresolved $refs (error everywhere)
    for path, ref in metrics.unresolved_refs:
        diags.append(
            Diagnostic(
                code="SC001",
                severity="error",
                target=target,
                path=path,
                message=f"Unresolved $ref '{ref}'.",
                hint="Define the referenced target under $defs or inline it.",
            )
        )

    # 2. Root must be type: "object" (no top-level anyOf/oneOf)
    if target in ("openai", "anthropic", "portable"):
        if root.get("type") != "object" or "anyOf" in root or "oneOf" in root:
            diags.append(
                Diagnostic(
                    code="SC002",
                    severity="error",
                    target=target,
                    path="$",
                    message=f"Root schema must be type: 'object' without top-level anyOf/oneOf for '{target}'.",
                    hint="Wrap top-level unions or arrays inside an object property.",
                )
            )

    # 3. Recursion / cyclic $ref limits
    if metrics.cyclic_refs and target in ("anthropic", "portable"):
        for cycle in metrics.cyclic_refs:
            diags.append(
                Diagnostic(
                    code="SC003",
                    severity="error",
                    target=target,
                    path="$",
                    message=f"Recursive $ref cycle detected: {' -> '.join(cycle)}.",
                    hint=f"'{target}' does not support recursive schemas; run `schemac compile --unroll-depth 2`.",
                )
            )

    # 4. Anthropic & Portable complexity budgets
    if target in ("anthropic", "portable"):
        if metrics.optional_params > ANTHROPIC_MAX_OPTIONAL_PARAMS:
            diags.append(
                Diagnostic(
                    code="SC004",
                    severity="error",
                    target=target,
                    path="$",
                    message=(
                        f"Schema has {metrics.optional_params} optional parameters "
                        f"(Anthropic strict cap is {ANTHROPIC_MAX_OPTIONAL_PARAMS})."
                    ),
                    hint="Convert optional fields to required nullable fields or split into smaller schemas.",
                )
            )
        if metrics.union_params > ANTHROPIC_MAX_UNION_PARAMS:
            diags.append(
                Diagnostic(
                    code="SC005",
                    severity="error",
                    target=target,
                    path="$",
                    message=(
                        f"Schema has {metrics.union_params} union/nullable parameters "
                        f"(Anthropic strict cap is {ANTHROPIC_MAX_UNION_PARAMS})."
                    ),
                    hint="Reduce nullable/anyOf/oneOf fields to 16 or fewer per request.",
                )
            )

    if target == "portable" and metrics.max_depth > PORTABLE_MAX_DEPTH:
        diags.append(
            Diagnostic(
                code="SC006",
                severity="warning",
                target=target,
                path="$",
                message=f"Nesting depth is {metrics.max_depth} (portable target recommends <= {PORTABLE_MAX_DEPTH}).",
                hint="Flatten deeply nested objects to avoid grammar compilation timeouts.",
            )
        )

    # 5. Per-node AST checks
    visited_refs: Set[str] = set()

    def walk(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return

        # $ref sibling keywords
        if "$ref" in node:
            siblings = [k for k in node.keys() if k != "$ref"]
            if siblings and target in ("openai", "portable"):
                diags.append(
                    Diagnostic(
                        code="SC007",
                        severity="error",
                        target=target,
                        path=path,
                        message=f"$ref cannot have sibling keywords ({', '.join(siblings)}) in '{target}' mode.",
                        hint="Move description/default into the target definition or inline the $ref.",
                    )
                )
            ref = node["$ref"]
            if isinstance(ref, str) and ref not in visited_refs:
                visited_refs.add(ref)
                resolved = resolve_local_ref(root, ref)
                if resolved is not None:
                    walk(resolved, path)
            return

        # Object strictness checks
        if node.get("type") == "object" or isinstance(node.get("properties"), dict):
            if target in ("openai", "anthropic", "portable"):
                if node.get("additionalProperties") is not False:
                    diags.append(
                        Diagnostic(
                            code="SC008",
                            severity="error",
                            target=target,
                            path=path,
                            message=f"Object missing 'additionalProperties: false' required by '{target}'.",
                            hint="Run `schemac compile` to inject additionalProperties: false automatically.",
                        )
                    )

            props = node.get("properties")
            if isinstance(props, dict):
                req = set(node.get("required") or [])
                if target in ("openai", "portable"):
                    missing_req = [k for k in props.keys() if k not in req]
                    if missing_req:
                        diags.append(
                            Diagnostic(
                                code="SC009",
                                severity="error",
                                target=target,
                                path=path,
                                message=(
                                    f"Properties not listed in 'required' ({', '.join(missing_req[:5])}"
                                    f"{'...' if len(missing_req) > 5 else ''}) for '{target}'."
                                ),
                                hint="OpenAI strict mode requires all properties in 'required' (use nullable types for optional fields).",
                            )
                        )

                if target in ("anthropic", "portable"):
                    for k in props.keys():
                        if k.lower() in ANTHROPIC_RISKY_FIELD_NAMES:
                            diags.append(
                                Diagnostic(
                                    code="SC010",
                                    severity="warning",
                                    target=target,
                                    path=f"{path}.properties.{k}",
                                    message=f"Field name '{k}' may trigger Anthropic reasoning-extraction refusals.",
                                    hint="Rename to 'rationale', 'notes', or 'explanation'.",
                                )
                            )

                for k, v in props.items():
                    walk(v, f"{path}.properties.{k}")

        # Provider-specific unsupported / silently-ignored keywords
        if target in ("anthropic", "portable"):
            for kw in ANTHROPIC_UNSUPPORTED_KEYWORDS:
                if kw in node:
                    diags.append(
                        Diagnostic(
                            code="SC011",
                            severity="error",
                            target=target,
                            path=path,
                            message=f"Keyword '{kw}' is rejected by '{target}' strict grammar compiler.",
                            hint="Run `schemac compile` to hoist constraint into description + local post-validator.",
                        )
                    )
            if "minItems" in node and node["minItems"] not in (0, 1):
                diags.append(
                    Diagnostic(
                        code="SC012",
                        severity="error",
                        target=target,
                        path=path,
                        message=f"'minItems: {node['minItems']}' exceeds Anthropic strict limit (only 0 or 1 allowed).",
                        hint="Clamp minItems to 1 in schema and validate exact count locally.",
                    )
                )

        if target == "gemini":
            for kw in GEMINI_SILENTLY_IGNORED_KEYWORDS:
                if kw in node:
                    diags.append(
                        Diagnostic(
                            code="SC013",
                            severity="warning",
                            target=target,
                            path=path,
                            message=f"Gemini accepts '{kw}' in schema but silently ignores it during decoding.",
                            hint="Enforce this constraint locally via `schemac validate --schema` or `--manifest`.",
                        )
                    )

        if target == "openai":
            for kw in OPENAI_UNSUPPORTED_STRICT_KEYWORDS:
                if kw in node:
                    diags.append(
                        Diagnostic(
                            code="SC014",
                            severity="error",
                            target=target,
                            path=path,
                            message=f"Keyword '{kw}' is unsupported in OpenAI strict mode.",
                            hint="Remove or lower with `schemac compile --target openai`.",
                        )
                    )

        if target == "gbnf":
            for kw in GBNF_NOT_ENFORCED_KEYWORDS:
                if kw in node:
                    diags.append(
                        Diagnostic(
                            code="SC015",
                            severity="warning",
                            target=target,
                            path=path,
                            message=f"Keyword '{kw}' is not enforced by CFG/GBNF decoding.",
                            hint="Validate the model response locally via `schemac validate --schema`.",
                        )
                    )

        if isinstance(node.get("items"), dict):
            walk(node["items"], f"{path}.items")
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            arr = node.get(key)
            if isinstance(arr, list):
                for idx, sub in enumerate(arr):
                    walk(sub, f"{path}.{key}[{idx}]")

    walk(root, "$")
