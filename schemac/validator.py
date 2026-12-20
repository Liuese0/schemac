"""Zero-dependency runtime validator enforcing stripped/ignored constraints locally."""

from __future__ import annotations

import datetime as _dt
import ipaddress
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urlparse

from .ir import resolve_local_ref


@dataclass(frozen=True)
class ValidationError:
    path: str
    keyword: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"path": self.path, "keyword": self.keyword, "message": self.message}


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON Schema equality where bool is never equal to int/float (True != 1)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _json_canonical_key(val: Any) -> str:
    """Deterministic type-tagged canonical key for uniqueItems (distinguishes 1 vs true vs '1')."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return f"bool:{val}"
    if isinstance(val, (int, float)):
        try:
            d = Decimal(str(val)).normalize()
            return f"num:{d}"
        except InvalidOperation:
            return f"num:{val}"
    if isinstance(val, str):
        return f"str:{json.dumps(val)}"
    if isinstance(val, list):
        return "arr:[" + ",".join(_json_canonical_key(v) for v in val) + "]"
    if isinstance(val, dict):
        items = ",".join(f"{json.dumps(k)}:{_json_canonical_key(val[k])}" for k in sorted(val.keys()))
        return "obj:{" + items + "}"
    return repr(val)


def _matches_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _check_format(val: str, fmt: str) -> bool:
    if fmt == "uuid":
        return _UUID_RE.match(val) is not None
    if fmt == "email":
        return _EMAIL_RE.match(val) is not None
    if fmt == "date":
        try:
            _dt.date.fromisoformat(val)
            return len(val) == 10
        except ValueError:
            return False
    if fmt == "date-time":
        if "T" not in val and "t" not in val:
            return False
        norm = val[:-1] + "+00:00" if val.endswith(("Z", "z")) else val
        try:
            _dt.datetime.fromisoformat(norm)
            return True
        except ValueError:
            return False
    if fmt == "ipv4":
        try:
            ipaddress.IPv4Address(val)
            return True
        except ValueError:
            return False
    if fmt == "ipv6":
        try:
            ipaddress.IPv6Address(val)
            return True
        except ValueError:
            return False
    if fmt == "uri":
        parsed = urlparse(val)
        return bool(parsed.scheme and (parsed.netloc or parsed.path))
    return True


def _is_multiple_of(val: int | float, divisor: int | float) -> bool:
    if divisor == 0:
        return True
    try:
        dv = Decimal(str(val))
        dd = Decimal(str(divisor))
        return (dv % dd) == 0
    except InvalidOperation:
        return False


def _validate_node(
    val: Any,
    node: Any,
    root_schema: Dict[str, Any],
    path: str,
    errors: List[ValidationError],
    active_refs: Set[Tuple[str, str]],
) -> None:
    if not isinstance(node, dict):
        return

    # Draft 2020-12 allows $ref alongside sibling keywords; guard against unproductive cycles
    if "$ref" in node and isinstance(node["$ref"], str):
        ref = node["$ref"]
        guard = (path, ref)
        if guard not in active_refs:
            target = resolve_local_ref(root_schema, ref)
            if target is not None:
                _validate_node(val, target, root_schema, path, errors, active_refs | {guard})
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        if siblings:
            _validate_node(val, siblings, root_schema, path, errors, active_refs)
        return

    if "const" in node and not _json_equal(val, node["const"]):
        errors.append(ValidationError(path, "const", f"Expected constant {node['const']!r}, got {val!r}."))
        return

    if "enum" in node and isinstance(node["enum"], list):
        if not any(_json_equal(val, candidate) for candidate in node["enum"]):
            errors.append(ValidationError(path, "enum", f"Value {val!r} not in enum {node['enum']!r}."))

    # Combinators evaluated against root_schema so nested $refs always resolve
    if "allOf" in node and isinstance(node["allOf"], list):
        for sub in node["allOf"]:
            _validate_node(val, sub, root_schema, path, errors, active_refs)

    if "anyOf" in node and isinstance(node["anyOf"], list):
        matched = False
        for sub in node["anyOf"]:
            branch_errs: List[ValidationError] = []
            _validate_node(val, sub, root_schema, path, branch_errs, active_refs)
            if not branch_errs:
                matched = True
                break
        if not matched:
            errors.append(ValidationError(path, "anyOf", "Value did not match any branch in anyOf."))

    if "oneOf" in node and isinstance(node["oneOf"], list):
        matches = 0
        for sub in node["oneOf"]:
            branch_errs = []
            _validate_node(val, sub, root_schema, path, branch_errs, active_refs)
            if not branch_errs:
                matches += 1
        if matches != 1:
            errors.append(ValidationError(path, "oneOf", f"Expected exactly 1 match in oneOf, got {matches}."))

    if "not" in node and isinstance(node["not"], dict):
        not_errs: List[ValidationError] = []
        _validate_node(val, node["not"], root_schema, path, not_errs, active_refs)
        if not not_errs:
            errors.append(ValidationError(path, "not", "Value matched forbidden 'not' schema."))

    # Type check (supports OpenAPI nullable: true)
    t = node.get("type")
    if node.get("nullable") is True and val is None:
        return
    if isinstance(t, str):
        if not _matches_type(val, t):
            errors.append(ValidationError(path, "type", f"Expected type '{t}', got {type(val).__name__}."))
            return
    elif isinstance(t, list):
        if not any(_matches_type(val, sub_t) for sub_t in t):
            errors.append(ValidationError(path, "type", f"Expected one of {t}, got {type(val).__name__}."))
            return

    # String bounds
    if isinstance(val, str):
        if "minLength" in node and len(val) < node["minLength"]:
            errors.append(ValidationError(path, "minLength", f"Length {len(val)} < minLength {node['minLength']}."))
        if "maxLength" in node and len(val) > node["maxLength"]:
            errors.append(ValidationError(path, "maxLength", f"Length {len(val)} > maxLength {node['maxLength']}."))
        if "pattern" in node and re.search(node["pattern"], val) is None:
            errors.append(ValidationError(path, "pattern", f"String {val!r} does not match /{node['pattern']}/."))
        if "format" in node and isinstance(node["format"], str):
            if not _check_format(val, node["format"]):
                errors.append(ValidationError(path, "format", f"String {val!r} is not a valid '{node['format']}'."))

    # Numeric bounds (exact Decimal modulo to avoid float drift)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if "minimum" in node and val < node["minimum"]:
            errors.append(ValidationError(path, "minimum", f"Value {val} < minimum {node['minimum']}."))
        if "maximum" in node and val > node["maximum"]:
            errors.append(ValidationError(path, "maximum", f"Value {val} > maximum {node['maximum']}."))
        if "exclusiveMinimum" in node and val <= node["exclusiveMinimum"]:
            errors.append(
                ValidationError(path, "exclusiveMinimum", f"Value {val} <= exclusiveMinimum {node['exclusiveMinimum']}.")
            )
        if "exclusiveMaximum" in node and val >= node["exclusiveMaximum"]:
            errors.append(
                ValidationError(path, "exclusiveMaximum", f"Value {val} >= exclusiveMaximum {node['exclusiveMaximum']}.")
            )
        if "multipleOf" in node and node["multipleOf"]:
            if not _is_multiple_of(val, node["multipleOf"]):
                errors.append(ValidationError(path, "multipleOf", f"Value {val} is not a multiple of {node['multipleOf']}."))

    # Array bounds
    if isinstance(val, list):
        if "minItems" in node and len(val) < node["minItems"]:
            errors.append(ValidationError(path, "minItems", f"Array length {len(val)} < minItems {node['minItems']}."))
        if "maxItems" in node and len(val) > node["maxItems"]:
            errors.append(ValidationError(path, "maxItems", f"Array length {len(val)} > maxItems {node['maxItems']}."))
        if node.get("uniqueItems"):
            seen = set()
            for item in val:
                key = _json_canonical_key(item)
                if key in seen:
                    errors.append(ValidationError(path, "uniqueItems", f"Duplicate item {item!r} violates uniqueItems."))
                    break
                seen.add(key)

        prefix = node.get("prefixItems")
        start_idx = 0
        if isinstance(prefix, list):
            for idx, sub in enumerate(prefix):
                if idx < len(val):
                    _validate_node(val[idx], sub, root_schema, f"{path}[{idx}]", errors, active_refs)
            start_idx = len(prefix)

        items = node.get("items")
        if isinstance(items, dict):
            for idx in range(start_idx, len(val)):
                _validate_node(val[idx], items, root_schema, f"{path}[{idx}]", errors, active_refs)
        elif items is False and len(val) > start_idx:
            errors.append(ValidationError(path, "items", f"Unexpected extra array items beyond index {start_idx - 1}."))

    # Object bounds
    if isinstance(val, dict):
        props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
        req = node.get("required") or []
        for k in req:
            if k not in val:
                errors.append(ValidationError(path, "required", f"Missing required property '{k}'."))

        if "minProperties" in node and len(val) < node["minProperties"]:
            errors.append(
                ValidationError(path, "minProperties", f"Object has {len(val)} properties < minProperties {node['minProperties']}.")
            )
        if "maxProperties" in node and len(val) > node["maxProperties"]:
            errors.append(
                ValidationError(path, "maxProperties", f"Object has {len(val)} properties > maxProperties {node['maxProperties']}.")
            )

        dep_req = node.get("dependentRequired")
        if isinstance(dep_req, dict):
            for trigger_key, required_keys in dep_req.items():
                if trigger_key in val:
                    for rk in required_keys:
                        if rk not in val:
                            errors.append(
                                ValidationError(
                                    path,
                                    "dependentRequired",
                                    f"Property '{trigger_key}' requires '{rk}'.",
                                )
                            )

        pattern_props = node.get("patternProperties") if isinstance(node.get("patternProperties"), dict) else {}
        addl = node.get("additionalProperties", True)
        prop_names_schema = node.get("propertyNames")

        for k, v in val.items():
            if isinstance(prop_names_schema, dict):
                _validate_node(k, prop_names_schema, root_schema, f"{path}.<key:{k}>", errors, active_refs)
            matched_known = k in props
            if matched_known:
                _validate_node(v, props[k], root_schema, f"{path}.{k}", errors, active_refs)
            matched_pattern = False
            for pat, pat_schema in pattern_props.items():
                if re.search(pat, k) is not None:
                    matched_pattern = True
                    _validate_node(v, pat_schema, root_schema, f"{path}.{k}", errors, active_refs)
            if not matched_known and not matched_pattern:
                if addl is False:
                    errors.append(ValidationError(f"{path}.{k}", "additionalProperties", f"Unexpected property '{k}'."))
                elif isinstance(addl, dict):
                    _validate_node(v, addl, root_schema, f"{path}.{k}", errors, active_refs)


def validate_instance(instance: Any, schema: Dict[str, Any]) -> List[ValidationError]:
    """Validate a JSON value against a JSON Schema (including numeric/string/regex/array bounds)."""
    errors: List[ValidationError] = []
    _validate_node(instance, schema, schema, "$", errors, set())
    return errors


def _navigate_constraint_path(root: Any, path: str) -> List[Tuple[str, Any]]:
    """Resolve a schemac manifest path like '$.assignee.team' or '$.items[].name' against a payload."""
    if not path.startswith("$"):
        return []
    tokens = [tok for tok in path[1:].split(".") if tok]
    current: List[Tuple[str, Any]] = [("$", root)]
    for tok in tokens:
        next_level: List[Tuple[str, Any]] = []
        is_array_step = tok.endswith("[]")
        key = tok[:-2] if is_array_step else tok
        for cur_path, cur_val in current:
            if key:
                if not isinstance(cur_val, dict) or key not in cur_val:
                    continue
                cur_val = cur_val[key]
                cur_path = f"{cur_path}.{key}"
            if is_array_step:
                if isinstance(cur_val, list):
                    for idx, elem in enumerate(cur_val):
                        next_level.append((f"{cur_path}[{idx}]", elem))
            else:
                next_level.append((cur_path, cur_val))
        current = next_level
        if not current:
            break
    return current


def validate_manifest(instance: Any, manifest: Dict[str, Any]) -> List[ValidationError]:
    """Validate a payload directly against stripped_constraints inside a schemac manifest JSON."""
    errors: List[ValidationError] = []
    constraints = manifest.get("stripped_constraints")
    if not isinstance(constraints, list):
        return errors

    for entry in constraints:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path", "$")
        kw = entry.get("keyword")
        val = entry.get("value")
        if not isinstance(kw, str) or not path.startswith("$"):
            continue
        targets = _navigate_constraint_path(instance, path)
        for target_path, target_val in targets:
            _validate_node(target_val, {kw: val}, {}, target_path, errors, set())
    return errors
