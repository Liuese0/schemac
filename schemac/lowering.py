"""Loss-tracked multi-target schema lowering compiler."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from .ir import find_ref_cycles, resolve_local_ref
from .rules import (
    ANTHROPIC_UNSUPPORTED_KEYWORDS,
    GEMINI_SILENTLY_IGNORED_KEYWORDS,
    OPENAI_UNSUPPORTED_STRICT_KEYWORDS,
)


@dataclass(frozen=True)
class StrippedConstraint:
    """A constraint stripped or ignored by the target LLM provider that must be validated locally."""

    path: str
    keyword: str
    value: Any
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "keyword": self.keyword,
            "value": self.value,
            "reason": self.reason,
        }


@dataclass
class CompileResult:
    target: str
    schema: Dict[str, Any]
    stripped: List[StrippedConstraint] = field(default_factory=list)
    transformations: List[str] = field(default_factory=list)

    def manifest_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "stripped_constraints": [s.to_dict() for s in self.stripped],
            "transformations": self.transformations,
        }


def _make_nullable(prop_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a property schema to accept null cleanly."""
    if "anyOf" in prop_schema:
        variants = prop_schema["anyOf"]
        if not any(isinstance(v, dict) and v.get("type") == "null" for v in variants):
            prop_schema["anyOf"] = [*variants, {"type": "null"}]
        return prop_schema
    t = prop_schema.get("type")
    if isinstance(t, list):
        if "null" not in t:
            prop_schema["type"] = [*t, "null"]
        return prop_schema
    if isinstance(t, str) and t != "null":
        prop_schema["type"] = [t, "null"]
        return prop_schema
    if "$ref" in prop_schema:
        ref = prop_schema.pop("$ref")
        prop_schema["anyOf"] = [{"$ref": ref}, {"type": "null"}]
    return prop_schema


def _append_hint(node: Dict[str, Any], hint: str) -> None:
    existing = node.get("description", "")
    if existing:
        if hint not in existing:
            node["description"] = f"{existing} [{hint}]"
    else:
        node["description"] = f"[{hint}]"


def _collect_referenced_defs(node: Any, root: Dict[str, Any], seen: Set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and ref not in seen:
            seen.add(ref)
            target = resolve_local_ref(root, ref)
            if target is not None:
                _collect_referenced_defs(target, root, seen)
        for k, v in node.items():
            if k not in ("$defs", "definitions"):
                _collect_referenced_defs(v, root, seen)
    elif isinstance(node, list):
        for item in node:
            _collect_referenced_defs(item, root, seen)


def _prune_unused_defs(root: Dict[str, Any], transforms: List[str]) -> None:
    """Dead-code elimination for unreferenced $defs/definitions entries."""
    referenced: Set[str] = set()
    _collect_referenced_defs(root, root, referenced)
    for defs_key in ("$defs", "definitions"):
        block = root.get(defs_key)
        if not isinstance(block, dict):
            continue
        removed: List[str] = []
        for name in list(block.keys()):
            ptr = f"#/{defs_key}/{name}"
            if ptr not in referenced:
                del block[name]
                removed.append(name)
        if removed:
            transforms.append(f"Pruned unused {defs_key} entries: {', '.join(sorted(removed))}")
        if not block:
            del root[defs_key]


def _unroll_recursive_refs(
    root: Dict[str, Any],
    max_depth: int,
    stripped: List[StrippedConstraint],
    transforms: List[str],
) -> Dict[str, Any]:
    """Unroll cyclic $ref edges up to max_depth so non-recursive targets accept them."""
    cycles = find_ref_cycles(root)
    cyclic_nodes: Set[str] = set()
    for cycle in cycles:
        cyclic_nodes.update(cycle)
    if not cyclic_nodes:
        return root

    def expand(node: Any, path: str, active_counts: Dict[str, int]) -> Any:
        if isinstance(node, list):
            return [expand(item, f"{path}[]", active_counts) for item in node]
        if not isinstance(node, dict):
            return node

        ref = node.get("$ref")
        if isinstance(ref, str) and ref in cyclic_nodes:
            depth_used = active_counts.get(ref, 0)
            if depth_used >= max_depth:
                stripped.append(
                    StrippedConstraint(
                        path=path,
                        keyword="$ref",
                        value=ref,
                        reason=f"cyclic $ref truncated at unroll_depth={max_depth}",
                    )
                )
                return {
                    "type": "null",
                    "description": f"[Truncated recursive $ref '{ref}' at depth {max_depth}]",
                }
            target = resolve_local_ref(root, ref)
            if isinstance(target, dict):
                merged = copy.deepcopy(target)
                for defs_k in ("$defs", "definitions"):
                    merged.pop(defs_k, None)
                for k, v in node.items():
                    if k != "$ref":
                        merged[k] = v
                next_counts = dict(active_counts)
                next_counts[ref] = depth_used + 1
                transforms.append(f"Unrolled recursive $ref '{ref}' at {path} (depth {depth_used + 1}/{max_depth}).")
                return expand(merged, path, next_counts)

        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "definitions"):
                out[k] = v
            elif k == "properties" and isinstance(v, dict):
                out[k] = {pk: expand(pv, f"{path}.{pk}", active_counts) for pk, pv in v.items()}
            elif k == "items":
                out[k] = expand(v, f"{path}[]", active_counts)
            elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                out[k] = [expand(sub, f"{path}.{k}[{i}]", active_counts) for i, sub in enumerate(v)]
            else:
                out[k] = v
        return out

    return expand(root, "$", {})


def compile_schema(
    schema: Dict[str, Any],
    target: str = "portable",
    hoist_hints: bool = True,
    unroll_depth: int = 0,
    prune_defs: bool = True,
) -> CompileResult:
    """Lower a JSON Schema into a specific provider's strict dialect with loss tracking."""
    if target not in ("openai", "anthropic", "gemini", "portable"):
        raise ValueError(f"Unsupported JSON lowering target: {target}")
    if unroll_depth < 0:
        raise ValueError("unroll_depth must be >= 0")

    root = copy.deepcopy(schema)
    stripped: List[StrippedConstraint] = []
    transforms: List[str] = []

    if unroll_depth > 0 and target in ("anthropic", "portable"):
        root = _unroll_recursive_refs(root, unroll_depth, stripped, transforms)

    needs_root_wrap = (
        target in ("openai", "anthropic", "portable")
        and (root.get("type") != "object" or "anyOf" in root or "oneOf" in root)
    )
    if needs_root_wrap:
        hoisted_defs: Dict[str, Any] = {}
        for defs_key in ("$defs", "definitions"):
            if defs_key in root:
                hoisted_defs[defs_key] = root.pop(defs_key)
        wrapped: Dict[str, Any] = {
            "type": "object",
            "properties": {"result": root},
            "required": ["result"],
            "additionalProperties": False,
        }
        wrapped.update(hoisted_defs)
        root = wrapped
        transforms.append("Wrapped non-object or top-level union root schema inside {result: ...} object.")

    def strip_kw(node: Dict[str, Any], path: str, kw: str, reason: str) -> None:
        if kw not in node:
            return
        val = node.pop(kw)
        stripped.append(StrippedConstraint(path=path, keyword=kw, value=val, reason=reason))
        if hoist_hints:
            _append_hint(node, f"Constraint: {kw}={val}")

    def lower_node(node: Any, path: str) -> Any:
        if not isinstance(node, dict):
            return node

        # Resolve $ref siblings for openai / portable
        if "$ref" in node and target in ("openai", "portable"):
            siblings = [k for k in list(node.keys()) if k != "$ref"]
            if siblings:
                resolved = resolve_local_ref(root, node["$ref"])
                if isinstance(resolved, dict):
                    merged = copy.deepcopy(resolved)
                    for k in siblings:
                        merged[k] = node[k]
                    transforms.append(f"Inlined $ref '{node['$ref']}' at {path} to preserve sibling keys.")
                    return lower_node(merged, path)
                for k in siblings:
                    strip_kw(node, path, k, f"$ref sibling not allowed in {target}")
            return node

        # Strip unsupported or silently ignored keywords
        if target in ("anthropic", "portable"):
            for kw in ANTHROPIC_UNSUPPORTED_KEYWORDS:
                strip_kw(node, path, kw, f"unsupported in {target} strict grammar")
            if "minItems" in node and node["minItems"] not in (0, 1):
                orig = node["minItems"]
                stripped.append(
                    StrippedConstraint(
                        path=path,
                        keyword="minItems",
                        value=orig,
                        reason=f"{target} allows only minItems 0 or 1",
                    )
                )
                node["minItems"] = 1
                if hoist_hints:
                    _append_hint(node, f"Constraint: minItems={orig}")

        elif target == "openai":
            for kw in OPENAI_UNSUPPORTED_STRICT_KEYWORDS:
                strip_kw(node, path, kw, "unsupported in openai strict mode")

        elif target == "gemini":
            for kw in GEMINI_SILENTLY_IGNORED_KEYWORDS:
                if kw in node:
                    stripped.append(
                        StrippedConstraint(
                            path=path,
                            keyword=kw,
                            value=node[kw],
                            reason="silently ignored by Gemini decoding",
                        )
                    )
                    if hoist_hints:
                        _append_hint(node, f"Constraint: {kw}={node[kw]}")

        # Object strictness lowering
        if node.get("type") == "object" or isinstance(node.get("properties"), dict):
            node.setdefault("type", "object")
            if target in ("openai", "anthropic", "portable"):
                if node.get("additionalProperties") is not False:
                    node["additionalProperties"] = False
                    transforms.append(f"Set additionalProperties: false at {path}")

            props = node.get("properties")
            if isinstance(props, dict):
                req_list = list(node.get("required") or [])
                req_set = set(req_list)

                if target in ("openai", "portable"):
                    for k, v in props.items():
                        if k not in req_set:
                            if isinstance(v, dict):
                                _make_nullable(v)
                            req_list.append(k)
                            req_set.add(k)
                            transforms.append(f"Made optional field '{path}.{k}' required+nullable for {target}")
                    node["required"] = req_list

                for k in list(props.keys()):
                    props[k] = lower_node(props[k], f"{path}.{k}")

        if isinstance(node.get("items"), dict):
            node["items"] = lower_node(node["items"], f"{path}[]")

        for key in ("anyOf", "oneOf", "allOf"):
            if isinstance(node.get(key), list):
                node[key] = [lower_node(sub, f"{path}.{key}[{i}]") for i, sub in enumerate(node[key])]

        return node

    # Lower $defs too
    for defs_key in ("$defs", "definitions"):
        defs_block = root.get(defs_key)
        if isinstance(defs_block, dict):
            for name in list(defs_block.keys()):
                defs_block[name] = lower_node(defs_block[name], f"#/{defs_key}/{name}")

    lowered = lower_node(root, "$")
    if prune_defs:
        _prune_unused_defs(lowered, transforms)

    return CompileResult(target=target, schema=lowered, stripped=stripped, transformations=transforms)
