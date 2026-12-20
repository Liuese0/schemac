<div align="center">

<img src="assets/hero.png" alt="schemac - Multi-Provider LLM Schema Compiler & GBNF Generator" width="100%" />

<br />

[![CI](https://github.com/Liuese0/schemac/actions/workflows/ci.yml/badge.svg)](https://github.com/Liuese0/schemac/actions/workflows/ci.yml)

**Stop guessing why Structured Outputs break across OpenAI, Anthropic, Gemini, and `llama.cpp`.**

Zero runtime dependencies · Pure Python 3.11+ · 19 tests passing on Linux, macOS, and Windows

[Quick Start](#quick-start) · [Why schemac](#the-problem) · [CLI Reference](#cli-usage) · [Python API](#python-api) · [Benchmarks](#benchmarks) · [Agent Skill](#agent-skill)

</div>

<br />

<div align="center">
  <img src="assets/demo-terminal.svg" alt="schemac --demo terminal output" width="100%" />
</div>

## The Problem

"Structured Outputs" and "Strict Tool Use" are not portable across LLM providers. A valid JSON Schema that works on OpenAI will throw a `400` on Anthropic, or quietly lose validation guarantees on Gemini at decode time:

| Constraint / Feature | OpenAI Strict | Anthropic Strict | Gemini `responseJsonSchema` | `llama.cpp` GBNF |
| :--- | :--- | :--- | :--- | :--- |
| Root `type: "object"` required | Yes | Yes | Recommended | Compiled to `root ::= ...` |
| `additionalProperties: false` | Required on every object | Required on every object | Optional | Enforced structurally |
| All properties in `required` | Required (nullable for optional) | Optional allowed (max 24/request) | Optional allowed | Optional via `O(N)` tail |
| Union / nullable parameters | Supported | Max 16 per request | Supported | Compiled to alternation |
| Numeric/string bounds (`minimum`, `maxLength`) | Partial | Rejected by grammar compiler | Silently ignored at decode time | Bounded `minLength`/`maxLength` |
| `minItems` / `maxItems` | Partial | `minItems` 0 or 1 only; `maxItems` rejected | Accepted | Exact repetition |
| Recursive `$ref` cycles | Supported | Rejected | Limited | Recursive non-terminals |
| `$ref` sibling keywords (`description`) | Rejected | Limited | Accepted | Inlined / resolved |

Manually stripping keywords to satisfy a fallback provider usually means silently losing validation. `schemac` treats LLM schemas as a compiler target problem:

```mermaid
flowchart LR
    S["JSON Schema"] --> IR["1. IR & $ref Graph<br/>Tarjan SCC · Budget Metrics"]
    IR --> CHK["2. Static Verifier<br/>openai · anthropic · gemini · portable · gbnf"]
    IR --> LOW["3. Loss-Tracked Lowering<br/>unroll · prune $defs · manifest"]
    IR --> GBNF["4. GBNF Codegen<br/>O(N) llama.cpp CFG"]
    LOW --> VAL["5. Local Post-Validator<br/>re-enforces stripped/ignored bounds"]
```

## Quick Start

Run the built-in multi-provider audit, portable lowering, and GBNF compiler without creating any files:

```bash
git clone https://github.com/Liuese0/schemac.git
cd schemac
python3 -m schemac --demo
```

Or install locally as a CLI command:

```bash
pip install -e .
schemac --demo
```

## CLI Usage

Exit codes follow standard compiler conventions: `0` pass, `1` check/validation failure, `2` invalid input or CLI usage error.

### 1. Static Compatibility Audit (`check`)

Audit one or more schemas against OpenAI, Anthropic, Gemini, `portable`, or `gbnf`. Use `--strict` in CI to fail on silent-ignore warnings as well as hard errors.

```bash
schemac check schema.json --targets openai,anthropic,gemini,portable
schemac check schemas/*.json --targets gemini --strict
schemac check schema.json --targets anthropic,gbnf --json
```

### 2. Loss-Tracked Lowering (`compile`)

Compile a source schema down to a provider-accepted dialect while recording every stripped or clamped constraint in a sidecar manifest and hoisting hints into `description` fields:

```bash
schemac compile schema.json --target portable --out portable.json --manifest stripped.json --check
schemac compile tree.schema.json --target anthropic --unroll-depth 2 --out anthropic.json --check
```

| Flag | Description |
| :--- | :--- |
| `--check` | Re-verifies the lowered schema against the target and exits `1` if hard errors remain |
| `--unroll-depth N` | Unrolls cyclic `$ref` schemas to fixed depth `N` for non-recursive targets (`anthropic`, `portable`) |
| `--manifest PATH` | Writes every stripped/clamped constraint to a JSON manifest for local post-validation |
| `--no-hints` | Disables hoisting stripped constraints into `description` fields |
| `--no-prune` | Keeps unreferenced `$defs`/`definitions` entries instead of dead-code pruning them |

### 3. `llama.cpp` GBNF Grammar Generation (`compile --target gbnf`)

Compile the same JSON Schema directly into a linear-size Context-Free Grammar (`.gbnf`) for local constrained decoding with `llama.cpp`:

```bash
schemac compile schema.json --target gbnf --out schema.gbnf
```

### 4. Local Post-Validation (`validate`)

Validate model outputs locally against the original source schema, the stripped-constraint manifest, or both:

```bash
schemac validate model_output.json --schema schema.json
cat model_output.json | schemac validate - --manifest stripped.json --json
```

## Python API

```python
from schemac import (
    check_schema,
    compile_gbnf,
    compile_schema,
    validate_instance,
    validate_manifest,
)

report = check_schema(my_schema, targets=("openai", "anthropic", "gemini", "gbnf"))
if report.has_errors:
    for diag in report.diagnostics:
        print(diag.target, diag.code, diag.path, diag.message)

compiled = compile_schema(my_schema, target="portable", unroll_depth=2)
# Send compiled.schema to any provider; track compiled.stripped locally

gbnf_grammar = compile_gbnf(my_schema)

errors = validate_instance(model_payload, my_schema)
manifest_errors = validate_manifest(model_payload, compiled.manifest_dict())
```

## Benchmarks

<div align="center">
  <img src="assets/benchmark.svg" alt="schemac microbenchmark chart" width="100%" />
</div>

Reproduce locally:

```bash
python3 -m schemac bench --iterations 1000
```

## Agent Skill

`schemac` ships with a ready-to-use skill at [`skills/schemac/SKILL.md`](skills/schemac/SKILL.md) so coding agents (Claude Code, Codex, Cursor, Gemini CLI) can automatically verify and lower structured-output schemas before committing them.

## Architecture & Diagnostics

<details>
<summary><strong>Module Breakdown & Diagnostic Codes (SC001-SC015)</strong></summary>

- `schemac/ir.py`: Parses JSON Schema into a typed IR, extracts `$defs`/`definitions` and root `#` reference edges, computes depth/optional/union budgets, and runs **Tarjan's SCC** to detect direct and mutual `$ref` cycles.
- `schemac/rules.py`: Provider rule tables (`SC001`-`SC015`) separating hard API rejections (`error`) from silent decode-time drops (`warning`), including GBNF non-CFG warnings (`SC015`).
- `schemac/lowering.py`: Rewrites schemas for `openai`, `anthropic`, `gemini`, or `portable`, wraps non-object/top-level union roots while hoisting `$defs`, unrolls recursive `$ref` cycles to fixed depth, prunes dead `$defs`, and emits a structured `StrippedConstraint` manifest.
- `schemac/gbnf.py`: Emits linear-size `llama.cpp` GBNF rules using right-recursive optional tails (`O(N)` instead of `O(2^N)`), exact `minItems`/`maxItems` and bounded `minLength`/`maxLength` repetition, `prefixItems` tuples, `allOf` merging, enums, unions, and recursive `$ref` non-terminals.
- `schemac/validator.py`: Zero-dependency runtime validator with strict JSON equality (`True != 1`), exact `Decimal` `multipleOf`, root-aware `$ref` resolution inside combinators with cycle guards, `format` checks (`email`, `uri`, `uuid`, `date`, `date-time`, `ipv4`, `ipv6`), `prefixItems`, `patternProperties`, `dependentRequired`, and direct `validate_manifest()` execution.

</details>

## Tradeoffs & Scope

- Covers the core JSON Schema Draft 2020-12 / Draft-07 subset used in LLM tool definitions and structured outputs. Exotic combinators (`if`/`then`/`else`, `dependentSchemas`, `unevaluatedProperties`, external HTTP `$ref` URIs) are intentionally out of scope in v0.1.
- GBNF codegen handles structural JSON grammar, bounded arrays/strings, tuples, enums, unions, and `$ref` rules; regex `pattern` compilation into CFG character automata is left to local post-validation.
- Provider limits evolve frequently. All limits are isolated in `schemac/rules.py` so updates are a single-file change.

## Development

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
