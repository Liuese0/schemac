"""JSON Schema -> llama.cpp GBNF Context-Free Grammar compiler."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .ir import resolve_local_ref

_PRIMITIVE_RULES = """# Primitive JSON rules
ws ::= [ \\t\\n\\r]*
string ::= "\\"" ([^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\bfnrt/] | "u" [0-9a-fA-F]{4}))* "\\"" ws
string-char ::= [^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\bfnrt/] | "u" [0-9a-fA-F]{4})
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
integer ::= ("-"? ([0-9] | [1-9] [0-9]*)) ws
boolean ::= ("true" | "false") ws
null ::= "null" ws
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array ::= "[" ws (value ("," ws value)*)? "]" ws
"""

_RESERVED_RULES = {
    "root",
    "ws",
    "string",
    "string-char",
    "number",
    "integer",
    "boolean",
    "null",
    "value",
    "object",
    "array",
}


def _sanitize_rule_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", name).strip("-").lower()
    return cleaned or "rule"


def _gbnf_literal(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _emit_bounded_repeat(item_expr: str, min_count: int, max_count: int | None) -> str:
    """Emit linear-size GBNF repetition for exact {min, max} bounds."""
    if min_count < 0:
        min_count = 0
    if max_count is None:
        if min_count == 0:
            return f"({item_expr})*"
        if min_count == 1:
            return f"({item_expr})+"
        return " ".join([item_expr] * min_count) + f" ({item_expr})*"
    if max_count < min_count:
        max_count = min_count
    parts = [item_expr] * min_count
    optional_extra = max_count - min_count
    if optional_extra > 0:
        parts.extend([f"({item_expr})?"] * optional_extra)
    return " ".join(parts) if parts else '""'


def _emit_array_bounds(item_rule: str, min_items: int, max_items: int | None) -> str:
    """Emit GBNF array expression enforcing exact minItems and maxItems."""
    if min_items < 0:
        min_items = 0
    if max_items is not None and max_items < min_items:
        max_items = min_items

    if max_items == 0:
        return '"[" ws "]" ws'
    if max_items is None:
        if min_items == 0:
            return f'"[" ws ({item_rule} ("," ws {item_rule})*)? "]" ws'
        if min_items == 1:
            return f'"[" ws {item_rule} ("," ws {item_rule})* "]" ws'
        rest = " ".join([f'"," ws {item_rule}'] * (min_items - 1))
        return f'"[" ws {item_rule} {rest} ("," ws {item_rule})* "]" ws'

    if min_items == 0:
        tail = "".join([f' ("," ws {item_rule})?'] * (max_items - 1))
        return f'"[" ws ({item_rule}{tail})? "]" ws'

    req_tail = " ".join([f'"," ws {item_rule}'] * (min_items - 1))
    opt_tail = " ".join([f'("," ws {item_rule})?'] * (max_items - min_items))
    inner = " ".join(p for p in [item_rule, req_tail, opt_tail] if p)
    return f'"[" ws {inner} "]" ws'


def compile_gbnf(schema: Dict[str, Any]) -> str:
    """Compile a JSON Schema into a linear-size deterministic llama.cpp GBNF grammar."""
    rules: Dict[str, str] = {}
    rule_order: List[str] = []
    ref_to_rule: Dict[str, str] = {}
    counter = 0

    def register(name: str, expr: str) -> str:
        if name not in rules:
            rule_order.append(name)
        rules[name] = expr
        return name

    def next_name(hint: str) -> str:
        nonlocal counter
        counter += 1
        return f"{_sanitize_rule_name(hint)}-{counter}"

    def emit(node: Any, name_hint: str) -> str:
        if not isinstance(node, dict):
            return "value"

        # $ref handling (supports recursion cleanly via named GBNF non-terminals)
        if "$ref" in node and isinstance(node["$ref"], str):
            ref = node["$ref"]
            if ref in ref_to_rule:
                return ref_to_rule[ref]
            target = resolve_local_ref(schema, ref)
            if target is None:
                return "value"
            rname = _sanitize_rule_name(ref.split("/")[-1])
            if rname in rules or rname in _RESERVED_RULES:
                rname = next_name(rname)
            ref_to_rule[ref] = rname
            # Placeholder before recursing to support self-recursive schemas
            register(rname, "value")
            body = emit(target, rname)
            rules[rname] = body
            return rname

        if "const" in node:
            lit = json.dumps(node["const"], ensure_ascii=False)
            return f"{_gbnf_literal(lit)} ws"

        if "enum" in node and isinstance(node["enum"], list) and node["enum"]:
            alts = [f"{_gbnf_literal(json.dumps(v, ensure_ascii=False))} ws" for v in node["enum"]]
            return "(" + " | ".join(alts) + ")"

        if "allOf" in node and isinstance(node["allOf"], list) and node["allOf"]:
            merged: Dict[str, Any] = {}
            merged_props: Dict[str, Any] = {}
            merged_req: List[str] = []
            for sub in node["allOf"]:
                resolved = resolve_local_ref(schema, sub["$ref"]) if isinstance(sub, dict) and "$ref" in sub else sub
                if not isinstance(resolved, dict):
                    continue
                if isinstance(resolved.get("properties"), dict):
                    merged_props.update(resolved["properties"])
                if isinstance(resolved.get("required"), list):
                    for rk in resolved["required"]:
                        if rk not in merged_req:
                            merged_req.append(rk)
                for k, v in resolved.items():
                    if k not in ("properties", "required"):
                        merged[k] = v
            if merged_props:
                merged["type"] = "object"
                merged["properties"] = merged_props
                merged["required"] = merged_req
            if merged:
                return emit(merged, name_hint)

        for union_key in ("anyOf", "oneOf"):
            if union_key in node and isinstance(node[union_key], list) and node[union_key]:
                alts = [emit(sub, f"{name_hint}-opt{i}") for i, sub in enumerate(node[union_key])]
                return "(" + " | ".join(alts) + ")"

        t = node.get("type")
        if isinstance(t, list) and t:
            alts = [emit({**node, "type": sub_t}, f"{name_hint}-{sub_t}") for sub_t in t]
            return "(" + " | ".join(alts) + ")"

        if t == "string":
            min_len = node.get("minLength")
            max_len = node.get("maxLength")
            if isinstance(min_len, int) or isinstance(max_len, int):
                lo = int(min_len) if isinstance(min_len, int) else 0
                hi = int(max_len) if isinstance(max_len, int) else None
                # Keep huge maxLength values compact instead of emitting thousands of copies
                if lo <= 64 and (hi is None or hi <= 64):
                    rep = _emit_bounded_repeat("string-char", lo, hi)
                    return f'"\\"" {rep} "\\"" ws'
            return "string"
        if t == "integer":
            return "integer"
        if t == "number":
            return "number"
        if t == "boolean":
            return "boolean"
        if t == "null":
            return "null"

        if t == "array" or "items" in node or "prefixItems" in node:
            prefix = node.get("prefixItems")
            if isinstance(prefix, list) and prefix:
                elem_rules: List[str] = []
                for idx, sub in enumerate(prefix):
                    sub_expr = emit(sub, f"{name_hint}-tuple{idx}")
                    sub_rule = next_name(f"{name_hint}-t{idx}")
                    register(sub_rule, sub_expr)
                    elem_rules.append(sub_rule)
                rest_schema = node.get("items")
                body = ' "," ws '.join(elem_rules)
                if isinstance(rest_schema, dict):
                    rest_expr = emit(rest_schema, f"{name_hint}-rest")
                    rest_rule = next_name(f"{name_hint}-rest")
                    register(rest_rule, rest_expr)
                    body += f' ("," ws {rest_rule})*'
                return f'"[" ws {body} "]" ws'

            item_schema = node.get("items")
            if isinstance(item_schema, dict):
                item_expr = emit(item_schema, f"{name_hint}-item")
                item_rule = next_name(f"{name_hint}-item")
                register(item_rule, item_expr)
                min_items = int(node.get("minItems", 0) or 0)
                raw_max = node.get("maxItems")
                max_items = int(raw_max) if isinstance(raw_max, int) and raw_max <= 32 else None
                return _emit_array_bounds(item_rule, min_items, max_items)
            return "array"

        if t == "object" or isinstance(node.get("properties"), dict):
            props = node.get("properties")
            if not isinstance(props, dict) or not props:
                return "object"
            required = set(node.get("required") or [])
            req_keys = [k for k in props.keys() if k in required]
            opt_keys = [k for k in props.keys() if k not in required]

            prop_rules: Dict[str, str] = {}
            for k, v in props.items():
                val_expr = emit(v, f"{name_hint}-{k}")
                kv_rule = next_name(f"{name_hint}-kv-{k}")
                key_lit = _gbnf_literal(json.dumps(k, ensure_ascii=False))
                register(kv_rule, f'{key_lit} ws ":" ws {val_expr}')
                prop_rules[k] = kv_rule

            parts: List[str] = ['"{" ws']
            if req_keys:
                parts.append(prop_rules[req_keys[0]])
                for k in req_keys[1:]:
                    parts.append(f'"," ws {prop_rules[k]}')
                for k in opt_keys:
                    parts.append(f'("," ws {prop_rules[k]})?')
            elif opt_keys:
                # O(N) right-recursive optional tail avoids exponential 2^N grammar expansion
                prev_rule = prop_rules[opt_keys[-1]]
                for k in reversed(opt_keys[:-1]):
                    tail_rule = next_name(f"{name_hint}-opt")
                    register(tail_rule, f'{prop_rules[k]} ("," ws {prev_rule})? | {prev_rule}')
                    prev_rule = tail_rule
                parts.append(f"({prev_rule})?")

            parts.append('"}" ws')
            return " ".join(parts)

        return "value"

    root_expr = emit(schema, "root")
    lines = [
        "# Generated by schemac (JSON Schema -> llama.cpp GBNF)",
        f"root ::= {root_expr}",
        "",
    ]
    for rname in rule_order:
        lines.append(f"{rname} ::= {rules[rname]}")
    if rule_order:
        lines.append("")
    lines.append(_PRIMITIVE_RULES.strip())
    return "\n".join(lines) + "\n"
