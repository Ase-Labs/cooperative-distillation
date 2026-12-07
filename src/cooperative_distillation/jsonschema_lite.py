"""A small JSON Schema validator covering the subset this project uses.

Why not the ``jsonschema`` package: the protocol contracts are the one place
where an unavailable dependency must never be a reason to skip validation.
The subset implemented here is exactly what ``schemas/*.json`` uses --
``type``, ``required``, ``properties``, ``additionalProperties``, ``enum``,
``items``, ``minimum``/``maximum``, ``minLength``/``maxLength``,
``minItems``/``maxItems``, ``pattern``, ``uniqueItems``, ``oneOf``/``anyOf``,
``const`` and ``$ref`` to ``#/definitions/*``.

If the real ``jsonschema`` package is installed, :func:`validate` uses it and
falls back to this implementation otherwise, so behaviour is identical in both
environments for the schemas actually shipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["ValidationError", "validate", "validate_lite", "load_schema"]


class ValidationError(ValueError):
    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors[:8]) or "validation failed")


_TYPES = {
    "object": dict,
    "array": (list, tuple),
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    py = _TYPES.get(expected)
    if py is None:
        return True
    return isinstance(value, py)


def _resolve(schema: Mapping[str, Any], root: Mapping[str, Any]) -> Mapping[str, Any]:
    ref = schema.get("$ref")
    if not ref:
        return schema
    if not str(ref).startswith("#/"):
        raise ValidationError(["unsupported $ref %r" % ref])
    node: Any = root
    for part in str(ref)[2:].split("/"):
        if not isinstance(node, Mapping) or part not in node:
            raise ValidationError(["unresolvable $ref %r" % ref])
        node = node[part]
    return node


def _walk(value: Any, schema: Mapping[str, Any], root: Mapping[str, Any],
          path: str, errors: List[str]) -> None:
    schema = _resolve(schema, root)

    if "const" in schema and value != schema["const"]:
        errors.append("%s: expected const %r" % (path, schema["const"]))

    types = schema.get("type")
    if types is not None:
        allowed = [types] if isinstance(types, str) else list(types)
        if not any(_type_ok(value, t) for t in allowed):
            errors.append("%s: expected type %s, got %s"
                          % (path, "|".join(allowed), type(value).__name__))
            return

    if "enum" in schema and value not in schema["enum"]:
        errors.append("%s: %r not in enum %s" % (path, value, schema["enum"]))

    for combinator in ("oneOf", "anyOf"):
        if combinator in schema:
            matches = 0
            sub_errors: List[str] = []
            for i, sub in enumerate(schema[combinator]):
                local: List[str] = []
                _walk(value, sub, root, "%s/%s[%d]" % (path, combinator, i), local)
                if not local:
                    matches += 1
                else:
                    sub_errors.extend(local)
            if combinator == "oneOf" and matches != 1:
                errors.append("%s: matched %d of %d oneOf branches"
                              % (path, matches, len(schema[combinator])))
            if combinator == "anyOf" and matches == 0:
                errors.append("%s: matched no anyOf branch (%s)"
                              % (path, sub_errors[0] if sub_errors else ""))

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append("%s: shorter than minLength %d" % (path, schema["minLength"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append("%s: longer than maxLength %d" % (path, schema["maxLength"]))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append("%s: does not match pattern %r" % (path, schema["pattern"]))

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append("%s: %r below minimum %r" % (path, value, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append("%s: %r above maximum %r" % (path, value, schema["maximum"]))
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append("%s: %r not above %r" % (path, value, schema["exclusiveMinimum"]))

    if isinstance(value, (list, tuple)):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append("%s: fewer than minItems %d" % (path, schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append("%s: more than maxItems %d" % (path, schema["maxItems"]))
        if schema.get("uniqueItems"):
            seen = [json.dumps(v, sort_keys=True, default=str) for v in value]
            if len(set(seen)) != len(seen):
                errors.append("%s: items are not unique" % path)
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for i, item in enumerate(value):
                _walk(item, item_schema, root, "%s[%d]" % (path, i), errors)

    if isinstance(value, Mapping):
        props: Mapping[str, Any] = schema.get("properties", {}) or {}
        for key in schema.get("required", []) or []:
            if key not in value:
                errors.append("%s: missing required property %r" % (path, key))
        for key, sub in props.items():
            if key in value:
                _walk(value[key], sub, root, "%s.%s" % (path, key), errors)
        extra = schema.get("additionalProperties", True)
        if extra is False:
            unknown = sorted(set(value) - set(props))
            if unknown:
                errors.append("%s: unexpected properties %s" % (path, unknown))
        elif isinstance(extra, Mapping):
            for key in sorted(set(value) - set(props)):
                _walk(value[key], extra, root, "%s.%s" % (path, key), errors)


def validate_lite(instance: Any, schema: Mapping[str, Any]) -> List[str]:
    errors: List[str] = []
    _walk(instance, schema, schema, "$", errors)
    return errors


def validate(instance: Any, schema: Mapping[str, Any], *, raise_on_error: bool = True
             ) -> List[str]:
    """Validate, preferring the real ``jsonschema`` package when present."""
    errors: List[str]
    try:
        import jsonschema  # type: ignore

        validator = jsonschema.Draft7Validator(schema)  # type: ignore[attr-defined]
        errors = ["%s: %s" % ("$." + ".".join(str(p) for p in e.absolute_path), e.message)
                  for e in sorted(validator.iter_errors(instance), key=str)]
    except ImportError:
        errors = validate_lite(instance, schema)
    if errors and raise_on_error:
        raise ValidationError(errors)
    return errors


_CACHE: Dict[str, Dict[str, Any]] = {}


def load_schema(path: str) -> Dict[str, Any]:
    if path not in _CACHE:
        with open(path, "r", encoding="utf-8") as handle:
            _CACHE[path] = json.load(handle)
    return _CACHE[path]
