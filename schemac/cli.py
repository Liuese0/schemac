"""CLI entrypoint for schemac."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .gbnf import compile_gbnf
from .lowering import compile_schema
from .rules import SUPPORTED_TARGETS, check_schema
from .validator import ValidationError, validate_instance, validate_manifest

DEMO_SCHEMA: Dict[str, Any] = {
    "title": "IncidentTriageAction",
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string", "pattern": "^INC-[0-9]{4,8}$"},
        "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "reasoning": {"type": "string", "minLength": 10, "maxLength": 500},
        "affected_services": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 2,
            "uniqueItems": True,
        },
        "assignee": {"$ref": "#/$defs/Owner", "description": "Primary on-call engineer"},
    },
    "required": ["ticket_id", "severity", "confidence"],
    "$defs": {
        "Owner": {
            "type": "object",
            "properties": {
                "handle": {"type": "string"},
                "team": {"type": "string"},
            },
            "required": ["handle"],
        }
    },
}


class CLIError(Exception):
    """User-facing CLI input error (prints clean message, exits with code 2)."""


def _load_json(path_str: str, *, expect_object: bool = False, label: str = "JSON") -> Any:
    try:
        if path_str == "-":
            raw = sys.stdin.read()
        else:
            raw = Path(path_str).read_text(encoding="utf-8")
    except OSError as exc:
        raise CLIError(f"Cannot read {label} '{path_str}': {exc.strerror or exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CLIError(f"Invalid {label} in '{path_str}' (line {exc.lineno}, col {exc.colno}): {exc.msg}") from exc

    if expect_object and not isinstance(data, dict):
        raise CLIError(f"Expected a JSON object for {label} '{path_str}', got {type(data).__name__}.")
    return data


def _format_check_text(schema: Dict[str, Any], targets: List[str], label: Optional[str] = None) -> tuple[str, bool, bool]:
    res = check_schema(schema, targets=targets)
    m = res.metrics
    lines: List[str] = []
    header = f"schemac {__version__} · targets: {', '.join(targets)}"
    if label:
        header = f"[{label}] {header}"
    lines.append(header)
    lines.append(
        f"Metrics: depth={m.max_depth}  props={m.total_properties}  "
        f"optional={m.optional_params}  unions={m.union_params}  refs={m.ref_count}  cycles={len(m.cyclic_refs)}"
    )
    lines.append("-" * 72)

    for target in targets:
        t_diags = res.by_target(target)
        errs = sum(1 for d in t_diags if d.severity == "error")
        warns = sum(1 for d in t_diags if d.severity == "warning")
        status = "PASS" if errs == 0 and warns == 0 else ("WARN" if errs == 0 else "FAIL")
        lines.append(f"[{status:<4}] {target:<10}  ({errs} errors, {warns} warnings)")
        for d in t_diags:
            tag = "ERR " if d.severity == "error" else "WARN"
            lines.append(f"  {tag} {d.code} {d.path}: {d.message}")
            if d.hint:
                lines.append(f"       hint: {d.hint}")
    lines.append("-" * 72)
    return "\n".join(lines), res.has_errors, res.has_warnings


def _run_bench(iterations: int) -> int:
    if iterations < 1:
        raise CLIError("--iterations must be >= 1.")

    complex_schema = {
        "type": "object",
        "properties": {
            **DEMO_SCHEMA["properties"],
            "nested": {
                "type": "object",
                "properties": {
                    f"field_{i}": {"type": "string", "minLength": 1, "maxLength": 64}
                    for i in range(12)
                },
                "required": ["field_0", "field_1"],
            },
        },
        "required": ["ticket_id", "severity", "confidence", "nested"],
        "$defs": DEMO_SCHEMA["$defs"],
    }

    t0 = time.perf_counter()
    for _ in range(iterations):
        check_schema(complex_schema, targets=("openai", "anthropic", "gemini", "portable"))
    t_check = (time.perf_counter() - t0) / iterations * 1e6

    t1 = time.perf_counter()
    for _ in range(iterations):
        compile_schema(complex_schema, target="portable")
    t_lower = (time.perf_counter() - t1) / iterations * 1e6

    t2 = time.perf_counter()
    for _ in range(iterations):
        compile_gbnf(complex_schema)
    t_gbnf = (time.perf_counter() - t2) / iterations * 1e6

    print(f"schemac microbenchmark ({iterations} iterations, 19-property nested schema)")
    print("-" * 64)
    print(f"  4-provider static check : {t_check:7.1f} us/schema  ({1e6 / t_check:8.0f} schemas/s)")
    print(f"  portable lowering pass  : {t_lower:7.1f} us/schema  ({1e6 / t_lower:8.0f} schemas/s)")
    print(f"  JSON Schema -> GBNF     : {t_gbnf:7.1f} us/schema  ({1e6 / t_gbnf:8.0f} schemas/s)")
    print("-" * 64)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="schemac",
        description="Multi-provider LLM strict JSON Schema verifier, loss-tracked compiler, and llama.cpp GBNF generator.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--demo", action="store_true", help="Run check + portable lowering + GBNF compile on a built-in schema.")

    sub = parser.add_subparsers(dest="command")

    p_check = sub.add_parser("check", help="Statically verify schema compatibility across LLM providers.")
    p_check.add_argument("schemas", nargs="+", help="One or more JSON Schema file paths (or '-' for stdin).")
    p_check.add_argument(
        "--targets",
        default="openai,anthropic,gemini",
        help=f"Comma-separated targets from: {', '.join(SUPPORTED_TARGETS)}.",
    )
    p_check.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors (CI mode).")
    p_check.add_argument("--json", action="store_true", help="Output diagnostics as JSON.")

    p_comp = sub.add_parser("compile", help="Lower a JSON Schema to a provider dialect or llama.cpp GBNF.")
    p_comp.add_argument("schema", help="Path to JSON Schema file (or '-' for stdin).")
    p_comp.add_argument(
        "--target",
        required=True,
        choices=["openai", "anthropic", "gemini", "portable", "gbnf"],
        help="Target dialect or grammar format.",
    )
    p_comp.add_argument("--out", default=None, help="Output file path (default: stdout).")
    p_comp.add_argument("--manifest", default=None, help="Write stripped-constraints post-validation manifest JSON to PATH.")
    p_comp.add_argument("--no-hints", action="store_true", help="Do not hoist stripped constraints into description fields.")
    p_comp.add_argument(
        "--unroll-depth",
        type=int,
        default=0,
        help="Unroll cyclic $ref schemas to fixed depth for anthropic/portable (default: 0, disabled).",
    )
    p_comp.add_argument("--no-prune", action="store_true", help="Keep unreferenced $defs/definitions entries.")
    p_comp.add_argument(
        "--check",
        action="store_true",
        help="Verify the lowered schema against the target after compiling and fail if errors remain.",
    )

    p_val = sub.add_parser("validate", help="Validate a JSON payload locally against a schema or stripped-constraint manifest.")
    p_val.add_argument("payload", help="Path to JSON payload file (or '-' for stdin).")
    p_val.add_argument("--schema", default=None, help="Path to original JSON Schema file.")
    p_val.add_argument("--manifest", default=None, help="Path to manifest JSON emitted by `schemac compile --manifest`.")
    p_val.add_argument("--json", action="store_true", help="Output validation errors as JSON.")

    p_bench = sub.add_parser("bench", help="Run deterministic compiler microbenchmarks.")
    p_bench.add_argument("--iterations", type=int, default=500, help="Benchmark iterations (default: 500).")

    return parser


def _run(argv: Optional[List[str]]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.demo:
        print("=== 1. Multi-Provider Static Audit (built-in IncidentTriageAction schema) ===")
        text, _, _ = _format_check_text(DEMO_SCHEMA, ["openai", "anthropic", "gemini", "portable"])
        print(text)
        compiled = compile_schema(DEMO_SCHEMA, target="portable")
        print(f"\n=== 2. Lowered to 'portable' ({len(compiled.stripped)} stripped constraints tracked) ===")
        for sc in compiled.stripped:
            print(f"  tracked: {sc.path} -> {sc.keyword}={sc.value!r} ({sc.reason})")
        gbnf = compile_gbnf(DEMO_SCHEMA)
        print("\n=== 3. Compiled llama.cpp GBNF Grammar (first 12 lines) ===")
        for line in gbnf.splitlines()[:12]:
            print(f"  {line}")
        return 0

    if args.command == "check":
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
        if not targets:
            raise CLIError(f"--targets must specify at least one of: {', '.join(SUPPORTED_TARGETS)}")
        invalid = [t for t in targets if t not in SUPPORTED_TARGETS]
        if invalid:
            raise CLIError(f"Unknown target(s): {', '.join(invalid)}. Choose from: {', '.join(SUPPORTED_TARGETS)}")
        if args.schemas.count("-") > 1:
            raise CLIError("stdin ('-') can only be specified once.")

        any_fail = False
        if args.json:
            if len(args.schemas) == 1:
                schema = _load_json(args.schemas[0], expect_object=True, label="schema")
                res = check_schema(schema, targets=targets)
                print(json.dumps(res.to_dict(), indent=2))
                any_fail = res.has_errors or (args.strict and res.has_warnings)
            else:
                batch: Dict[str, Any] = {}
                for path_str in args.schemas:
                    schema = _load_json(path_str, expect_object=True, label="schema")
                    res = check_schema(schema, targets=targets)
                    batch[path_str] = res.to_dict()
                    if res.has_errors or (args.strict and res.has_warnings):
                        any_fail = True
                print(json.dumps({"ok": not any_fail, "files": batch}, indent=2))
            return 1 if any_fail else 0

        multi = len(args.schemas) > 1
        for path_str in args.schemas:
            schema = _load_json(path_str, expect_object=True, label="schema")
            text, has_err, has_warn = _format_check_text(schema, targets, label=path_str if multi else None)
            print(text)
            if has_err or (args.strict and has_warn):
                any_fail = True
        return 1 if any_fail else 0

    if args.command == "compile":
        if args.unroll_depth < 0:
            raise CLIError("--unroll-depth must be >= 0.")
        schema = _load_json(args.schema, expect_object=True, label="schema")
        exit_code = 0
        if args.target == "gbnf":
            out_text = compile_gbnf(schema)
        else:
            res = compile_schema(
                schema,
                target=args.target,
                hoist_hints=not args.no_hints,
                unroll_depth=args.unroll_depth,
                prune_defs=not args.no_prune,
            )
            out_text = json.dumps(res.schema, indent=2) + "\n"
            if args.manifest:
                Path(args.manifest).write_text(json.dumps(res.manifest_dict(), indent=2) + "\n", encoding="utf-8")
            if args.check:
                verify_targets = ("openai", "anthropic") if args.target == "portable" else (args.target,)
                verify = check_schema(res.schema, targets=verify_targets)
                if verify.has_errors:
                    for d in verify.diagnostics:
                        if d.severity == "error":
                            print(
                                f"schemac: post-compile error [{d.target}] {d.code} {d.path}: {d.message}",
                                file=sys.stderr,
                            )
                    exit_code = 1
        if args.out:
            Path(args.out).write_text(out_text, encoding="utf-8")
        else:
            sys.stdout.write(out_text)
        return exit_code

    if args.command == "validate":
        if not args.schema and not args.manifest:
            raise CLIError("validate requires --schema and/or --manifest.")
        stdin_uses = sum(1 for p in (args.payload, args.schema, args.manifest) if p == "-")
        if stdin_uses > 1:
            raise CLIError("stdin ('-') can only be used for one argument at a time.")
        payload = _load_json(args.payload, expect_object=False, label="payload")
        errs: List[ValidationError] = []
        seen_keys = set()
        if args.schema:
            for e in validate_instance(payload, _load_json(args.schema, expect_object=True, label="schema")):
                key = (e.path, e.keyword)
                if key not in seen_keys:
                    seen_keys.add(key)
                    errs.append(e)
        if args.manifest:
            for e in validate_manifest(payload, _load_json(args.manifest, expect_object=True, label="manifest")):
                key = (e.path, e.keyword)
                if key not in seen_keys:
                    seen_keys.add(key)
                    errs.append(e)
        if args.json:
            print(json.dumps({"valid": len(errs) == 0, "errors": [e.to_dict() for e in errs]}, indent=2))
        else:
            if not errs:
                print("VALID: payload satisfies all schema constraints.")
            else:
                print(f"INVALID: {len(errs)} constraint violation(s):")
                for e in errs:
                    print(f"  {e.path} [{e.keyword}]: {e.message}")
        return 0 if not errs else 1

    if args.command == "bench":
        return _run_bench(args.iterations)

    parser.print_help()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    try:
        return _run(argv)
    except CLIError as exc:
        print(f"schemac: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
