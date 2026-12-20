"""Comprehensive unit, compiler, and CLI integration tests for schemac."""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import schemac
from schemac.cli import DEMO_SCHEMA
from schemac.gbnf import compile_gbnf
from schemac.ir import analyze_metrics, find_ref_cycles
from schemac.lowering import compile_schema
from schemac.rules import check_schema
from schemac.validator import validate_instance, validate_manifest


def _extract_gbnf_rules(grammar: str) -> dict[str, str]:
    rules: dict[str, str] = {}
    for line in grammar.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "::=" not in stripped:
            continue
        name, body = stripped.split("::=", 1)
        rules[name.strip()] = body.strip()
    return rules


def _find_undefined_gbnf_refs(grammar: str) -> set[str]:
    rules = _extract_gbnf_rules(grammar)
    defined = set(rules.keys())
    undefined: set[str] = set()
    for body in rules.values():
        cleaned = re.sub(r'"(?:\\.|[^"\\])*"', " ", body)
        cleaned = re.sub(r"\[(?:\\.|[^\]\\])*\]", " ", cleaned)
        for token in re.findall(r"\b[a-zA-Z][a-zA-Z0-9-]*\b", cleaned):
            if token not in defined:
                undefined.add(token)
    return undefined


def _run_cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "schemac", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )


class IRAndCycleTests(unittest.TestCase):
    def test_public_api_exports(self) -> None:
        for sym in ("check_schema", "compile_schema", "compile_gbnf", "validate_instance", "validate_manifest"):
            self.assertTrue(hasattr(schemac, sym), f"Missing public export: {sym}")

    def test_tarjan_detects_direct_and_mutual_cycles(self) -> None:
        schema = {
            "type": "object",
            "properties": {"node": {"$ref": "#/$defs/NodeA"}},
            "required": ["node"],
            "$defs": {
                "NodeA": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/NodeB"}},
                    "required": ["next"],
                },
                "NodeB": {
                    "type": "object",
                    "properties": {"back": {"$ref": "#/$defs/NodeA"}},
                    "required": ["back"],
                },
            },
        }
        cycles = find_ref_cycles(schema)
        self.assertEqual(len(cycles), 1)
        self.assertIn("#/$defs/NodeA", cycles[0])
        self.assertIn("#/$defs/NodeB", cycles[0])

        res = check_schema(schema, targets=("anthropic", "openai"))
        anth_codes = [d.code for d in res.by_target("anthropic")]
        self.assertIn("SC003", anth_codes)

    def test_root_self_recursion_pointer_detected(self) -> None:
        schema = {
            "type": "object",
            "properties": {"child": {"$ref": "#"}},
            "required": [],
            "additionalProperties": False,
        }
        cycles = find_ref_cycles(schema)
        self.assertEqual(cycles, [["#", "#"]])
        res = check_schema(schema, targets=("anthropic",))
        self.assertIn("SC003", {d.code for d in res.diagnostics})

    def test_anthropic_union_and_optional_caps(self) -> None:
        props = {f"p{i}": {"type": ["string", "null"]} for i in range(25)}
        schema = {"type": "object", "properties": props, "required": [], "additionalProperties": False}
        metrics = analyze_metrics(schema)
        self.assertEqual(metrics.optional_params, 25)
        self.assertEqual(metrics.union_params, 25)

        res = check_schema(schema, targets=("anthropic",))
        codes = {d.code for d in res.diagnostics}
        self.assertIn("SC004", codes)
        self.assertIn("SC005", codes)

    def test_gbnf_target_warns_on_non_cfg_keywords(self) -> None:
        res = check_schema(DEMO_SCHEMA, targets=("gbnf",))
        self.assertFalse(res.has_errors)
        self.assertTrue(res.has_warnings)
        self.assertIn("SC015", {d.code for d in res.diagnostics})


class LoweringAndValidationTests(unittest.TestCase):
    def test_portable_lowering_passes_openai_and_anthropic_checks(self) -> None:
        compiled = compile_schema(DEMO_SCHEMA, target="portable")
        self.assertGreaterEqual(len(compiled.stripped), 4)
        recheck = check_schema(compiled.schema, targets=("openai", "anthropic"))
        self.assertFalse(recheck.has_errors, f"Unexpected errors after lowering: {recheck.diagnostics}")

    def test_root_union_wrap_hoists_defs(self) -> None:
        schema = {
            "anyOf": [{"$ref": "#/$defs/A"}, {"type": "string"}],
            "$defs": {
                "A": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                    "required": ["x"],
                }
            },
        }
        compiled = compile_schema(schema, target="portable")
        self.assertIn("$defs", compiled.schema)
        self.assertNotIn("$defs", compiled.schema["properties"]["result"])
        recheck = check_schema(compiled.schema, targets=("openai", "anthropic"))
        self.assertFalse(recheck.has_errors, f"Unexpected errors after root wrap: {recheck.diagnostics}")

    def test_unused_defs_are_pruned_while_referenced_defs_stay(self) -> None:
        schema = copy.deepcopy(DEMO_SCHEMA)
        schema["$defs"]["DeadHelper"] = {"type": "object", "properties": {"x": {"type": "string"}}}
        compiled = compile_schema(schema, target="portable")
        self.assertIn("Owner", compiled.schema.get("$defs", {}))
        self.assertNotIn("DeadHelper", compiled.schema.get("$defs", {}))
        self.assertTrue(any("DeadHelper" in t for t in compiled.transformations))

    def test_recursive_unroll_eliminates_anthropic_cycle_error(self) -> None:
        tree_schema = {
            "type": "object",
            "properties": {"root": {"$ref": "#/$defs/Node"}},
            "required": ["root"],
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "child": {"$ref": "#/$defs/Node"},
                    },
                    "required": ["label"],
                }
            },
        }
        before = check_schema(tree_schema, targets=("anthropic",))
        self.assertIn("SC003", {d.code for d in before.diagnostics})

        compiled = compile_schema(tree_schema, target="anthropic", unroll_depth=2)
        after = check_schema(compiled.schema, targets=("anthropic",))
        self.assertNotIn("SC003", {d.code for d in after.diagnostics})
        self.assertFalse(after.has_errors, f"Unexpected errors after unroll: {after.diagnostics}")
        self.assertTrue(any(s.keyword == "$ref" for s in compiled.stripped))

    def test_gemini_silently_ignored_warnings(self) -> None:
        res = check_schema(DEMO_SCHEMA, targets=("gemini",))
        codes = {d.code for d in res.diagnostics}
        self.assertIn("SC013", codes)

    def test_runtime_validator_catches_stripped_constraints(self) -> None:
        bad_payload = {
            "ticket_id": "BAD-1",
            "severity": "sev1",
            "confidence": 1.5,
            "affected_services": ["api"],
        }
        errs = validate_instance(bad_payload, DEMO_SCHEMA)
        keywords = {e.keyword for e in errs}
        self.assertIn("pattern", keywords)
        self.assertIn("maximum", keywords)
        self.assertIn("minItems", keywords)

        good_payload = {
            "ticket_id": "INC-2048",
            "severity": "sev2",
            "confidence": 0.85,
            "affected_services": ["api", "billing"],
        }
        self.assertEqual(validate_instance(good_payload, DEMO_SCHEMA), [])

    def test_manifest_validation_enforces_stripped_constraints(self) -> None:
        compiled = compile_schema(DEMO_SCHEMA, target="portable")
        manifest = compiled.manifest_dict()
        bad_payload = {"confidence": 1.7, "reasoning": "short", "affected_services": ["api"]}
        errs = validate_manifest(bad_payload, manifest)
        keywords = {e.keyword for e in errs}
        self.assertIn("maximum", keywords)
        self.assertIn("minLength", keywords)
        self.assertIn("minItems", keywords)

    def test_validator_handles_strict_json_equality_decimal_and_nested_refs(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "ratio": {"type": "number", "multipleOf": 0.1},
                "flag": {"const": True},
                "mixed": {"type": "array", "uniqueItems": True},
                "target": {"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]},
                "email": {"type": "string", "format": "email"},
            },
            "required": ["ratio", "flag", "mixed", "target", "email"],
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {"id": {"type": "integer", "minimum": 1}},
                    "required": ["id"],
                }
            },
        }
        good = {"ratio": 0.3, "flag": True, "mixed": [1, True], "target": {"id": 5}, "email": "dev@example.com"}
        self.assertEqual(validate_instance(good, schema), [])

        bad = {"ratio": 0.35, "flag": 1, "mixed": [1, 1], "target": {"id": 0}, "email": "not-an-email"}
        kws = {e.keyword for e in validate_instance(bad, schema)}
        self.assertEqual(kws, {"multipleOf", "const", "uniqueItems", "anyOf", "format"})

    def test_validator_guards_against_unproductive_ref_cycle(self) -> None:
        malformed = {"$ref": "#/$defs/Loop", "$defs": {"Loop": {"$ref": "#/$defs/Loop"}}}
        self.assertEqual(validate_instance({"anything": 1}, malformed), [])


class GBNFCompilerTests(unittest.TestCase):
    def test_gbnf_emits_valid_root_and_enums(self) -> None:
        gbnf = compile_gbnf(DEMO_SCHEMA)
        self.assertIn("root ::=", gbnf)
        self.assertIn('"\\"sev1\\""', gbnf)
        self.assertIn("ws ::=", gbnf)
        self.assertEqual(_find_undefined_gbnf_refs(gbnf), set())

    def test_gbnf_all_optional_object_is_linear_size(self) -> None:
        schema = {
            "type": "object",
            "properties": {f"k{i}": {"type": "string"} for i in range(15)},
            "required": [],
        }
        gbnf = compile_gbnf(schema)
        self.assertEqual(_find_undefined_gbnf_refs(gbnf), set())
        self.assertLess(len(gbnf), 4096)

    def test_gbnf_bounded_arrays_strings_and_tuples(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "code": {"type": "string", "minLength": 2, "maxLength": 4},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3},
                "pair": {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "boolean"}]},
            },
            "required": ["code", "tags", "pair"],
        }
        gbnf = compile_gbnf(schema)
        self.assertEqual(_find_undefined_gbnf_refs(gbnf), set())
        self.assertIn("string-char", gbnf)
        self.assertIn("pair-t0", gbnf)
        self.assertIn("pair-t1", gbnf)


class CLIIntegrationTests(unittest.TestCase):
    def test_cli_check_compile_validate_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            schema_path = tmp_dir / "schema.json"
            out_path = tmp_dir / "portable.json"
            manifest_path = tmp_dir / "manifest.json"
            schema_path.write_text(json.dumps(DEMO_SCHEMA), encoding="utf-8")

            # 1. check fails with exit 1 on unlowered schema, warnings-only gemini fails only with --strict
            r_gemini = _run_cli("check", str(schema_path), "--targets", "gemini")
            self.assertEqual(r_gemini.returncode, 0)
            r_gemini_strict = _run_cli("check", str(schema_path), "--targets", "gemini", "--strict")
            self.assertEqual(r_gemini_strict.returncode, 1)

            # 2. compile --target portable --check emits valid schema + manifest and exits 0
            r_comp = _run_cli(
                "compile",
                str(schema_path),
                "--target",
                "portable",
                "--out",
                str(out_path),
                "--manifest",
                str(manifest_path),
                "--check",
            )
            self.assertEqual(r_comp.returncode, 0, r_comp.stderr)
            self.assertTrue(out_path.exists())
            self.assertTrue(manifest_path.exists())

            # 3. validate via stdin against manifest catches stripped violation cleanly
            bad_payload = json.dumps({"confidence": 9.9, "reasoning": "hi", "affected_services": ["a"]})
            r_val = _run_cli("validate", "-", "--manifest", str(manifest_path), "--json", stdin_text=bad_payload)
            self.assertEqual(r_val.returncode, 1)
            parsed = json.loads(r_val.stdout)
            self.assertFalse(parsed["valid"])
            self.assertGreaterEqual(len(parsed["errors"]), 3)

    def test_cli_clean_errors_exit_2_without_traceback(self) -> None:
        r_missing = _run_cli("check", "/nonexistent/does_not_exist.json")
        self.assertEqual(r_missing.returncode, 2)
        self.assertIn("schemac: error:", r_missing.stderr)
        self.assertNotIn("Traceback", r_missing.stderr)

        r_bad_json = _run_cli("check", "-", stdin_text="{not valid json")
        self.assertEqual(r_bad_json.returncode, 2)
        self.assertIn("Invalid schema", r_bad_json.stderr)

        r_bad_root = _run_cli("check", "-", stdin_text="[1, 2, 3]")
        self.assertEqual(r_bad_root.returncode, 2)
        self.assertIn("Expected a JSON object", r_bad_root.stderr)

        r_bad_target = _run_cli("check", "-", "--targets", "unknown_llm", stdin_text="{}")
        self.assertEqual(r_bad_target.returncode, 2)
        self.assertIn("Unknown target", r_bad_target.stderr)

        r_bad_bench = _run_cli("bench", "--iterations", "0")
        self.assertEqual(r_bad_bench.returncode, 2)


if __name__ == "__main__":
    unittest.main()
