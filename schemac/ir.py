"""Canonical Schema IR, $ref graph builder, and Tarjan's SCC cycle detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class SchemaMetrics:
    """Static complexity metrics computed in a single AST pass."""

    max_depth: int = 0
    total_properties: int = 0
    optional_params: int = 0
    union_params: int = 0
    ref_count: int = 0
    cyclic_refs: List[List[str]] = field(default_factory=list)
    unresolved_refs: List[Tuple[str, str]] = field(default_factory=list)
    def_names: List[str] = field(default_factory=list)


def get_defs_map(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Return combined $defs / definitions dictionary."""
    defs: Dict[str, Any] = {}
    for key in ("$defs", "definitions"):
        block = schema.get(key)
        if isinstance(block, dict):
            defs.update(block)
    return defs


def resolve_local_ref(root: Dict[str, Any], ref: str) -> Optional[Any]:
    """Resolve an internal JSON Pointer ref like '#' or '#/$defs/User'."""
    if not isinstance(ref, str):
        return None
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return None
    parts = ref[2:].split("/")
    cur: Any = root
    for part in parts:
        unescaped = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and unescaped in cur:
            cur = cur[unescaped]
        else:
            return None
    return cur


def _extract_ref_edges(node: Any, out: Set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and (ref == "#" or ref.startswith("#/")):
            out.add(ref)
        for k, v in node.items():
            if k not in ("$defs", "definitions"):
                _extract_ref_edges(v, out)
    elif isinstance(node, list):
        for item in node:
            _extract_ref_edges(item, out)


def find_ref_cycles(root: Dict[str, Any]) -> List[List[str]]:
    """Detect cyclic $ref dependencies using Tarjan's Strongly Connected Components algorithm."""
    graph: Dict[str, Set[str]] = {}

    for prefix in ("$defs", "definitions"):
        block = root.get(prefix)
        if not isinstance(block, dict):
            continue
        for name, body in block.items():
            node_id = f"#/{prefix}/{name}"
            edges: Set[str] = set()
            _extract_ref_edges(body, edges)
            graph[node_id] = edges

    root_edges: Set[str] = set()
    _extract_ref_edges(root, root_edges)
    graph["#"] = root_edges

    index_counter = 0
    stack: List[str] = []
    on_stack: Set[str] = set()
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    cycles: List[List[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(graph.get(v, set())):
            if w not in graph:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            scc: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                cycles.append(list(reversed(scc)))
            elif len(scc) == 1 and v in graph.get(v, set()):
                cycles.append([v, v])

    for vertex in sorted(graph.keys()):
        if vertex not in indices:
            strongconnect(vertex)

    return cycles


def _is_union_node(node: Dict[str, Any]) -> bool:
    if "anyOf" in node or "oneOf" in node:
        return True
    t = node.get("type")
    if isinstance(t, list) and len(t) > 1:
        return True
    return False


def analyze_metrics(root: Dict[str, Any]) -> SchemaMetrics:
    """Compute static complexity metrics (depth, optional params, unions, cycles)."""
    metrics = SchemaMetrics()
    defs = get_defs_map(root)
    metrics.def_names = sorted(defs.keys())
    metrics.cyclic_refs = find_ref_cycles(root)

    def walk(node: Any, path: str, depth: int, active_refs: Set[str]) -> None:
        if not isinstance(node, dict):
            return
        if depth > metrics.max_depth:
            metrics.max_depth = depth

        ref = node.get("$ref")
        if isinstance(ref, str):
            metrics.ref_count += 1
            target = resolve_local_ref(root, ref)
            if target is None:
                metrics.unresolved_refs.append((path, ref))
            elif ref not in active_refs:
                walk(target, path, depth, active_refs | {ref})
            return

        if _is_union_node(node):
            metrics.union_params += 1

        props = node.get("properties")
        if isinstance(props, dict):
            req = set(node.get("required") or [])
            for prop_name, prop_schema in props.items():
                metrics.total_properties += 1
                if prop_name not in req:
                    metrics.optional_params += 1
                walk(prop_schema, f"{path}.properties.{prop_name}", depth + 1, active_refs)

        items = node.get("items")
        if isinstance(items, dict):
            walk(items, f"{path}.items", depth + 1, active_refs)
        elif isinstance(items, list):
            for idx, sub in enumerate(items):
                walk(sub, f"{path}.items[{idx}]", depth + 1, active_refs)

        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            arr = node.get(key)
            if isinstance(arr, list):
                for idx, sub in enumerate(arr):
                    walk(sub, f"{path}.{key}[{idx}]", depth + 1, active_refs)

        addl = node.get("additionalProperties")
        if isinstance(addl, dict):
            walk(addl, f"{path}.additionalProperties", depth + 1, active_refs)

    walk(root, "$", 0, set())
    return metrics
