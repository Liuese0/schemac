---
name: schemac
description: Verify and compile JSON Schemas across OpenAI strict, Anthropic strict, Google Gemini, portable, and llama.cpp GBNF targets. Use when debugging 400 structured output schema errors or migrating tool schemas across LLM providers.
---

# schemac Agent Skill

1. Run `python -m schemac check <schema.json> --targets openai,anthropic,gemini,portable,gbnf` (add `--strict` in CI to fail on silent-ignore warnings too) to catch provider rejections, recursive `$ref` cycles, and decode-time drops.
2. Run `python -m schemac compile <schema.json> --target <target> --out lowered.json --manifest postval.json --check` to emit a verified strict-compatible schema with dead `$defs` pruned and stripped constraints tracked. Add `--unroll-depth 2` when lowering recursive schemas for Anthropic or portable targets.
3. For local `llama.cpp` constrained decoding, run `python -m schemac compile <schema.json> --target gbnf --out grammar.gbnf`.
4. Validate model outputs locally against the original schema or stripped-constraint manifest using `python -m schemac validate output.json --schema <schema.json>` or `python -m schemac validate output.json --manifest postval.json`.
