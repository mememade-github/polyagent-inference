"""Strict function arguments. Each engine separately declares its native constraints.

Only schemas we can also check on the caller's decoded arguments are admitted.
This is independent of the schema for response_format.
"""
from __future__ import annotations

import json
import math
import re
from typing import Iterator

from .rejection import reject

VALUE_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
KEYS = {"object": {"properties", "required", "additionalProperties"}, "array": {"items"},
        "string": {"enum", "pattern"}, "number": set(), "integer": {"minimum", "maximum"}, "boolean": set()}
# One bounded ASCII class between literal affixes. No nested repetition, groups or engine-specific escapes.
AFFIX = r"(?:[A-Za-z0-9_/-]|\\\.)*"
ASCII_CLASS = r"\[(?:a-z|A-Z|0-9|[A-Za-z0-9_])+-?\]"
BOUNDS = r"\{([0-9]{1,3}),([0-9]{1,3})\}"
PATTERN = re.compile(rf"\^{AFFIX}{ASCII_CLASS}{BOUNDS}{AFFIX}\$")
ANNOTATIONS = {"title", "description"}


def check_parameters(where: str, schema: object) -> None:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise reject(where, "strict tools require an object schema")
    try:
        _check_schema(where, schema)
    except RecursionError:
        raise reject(where, "schema is too deeply nested") from None


def _check_schema(where: str, schema: object) -> None:
    kind = schema.get("type") if isinstance(schema, dict) else None
    if not isinstance(kind, str) or kind not in KEYS:
        raise reject(where, "unsupported strict schema type")
    unknown = set(schema) - {"type"} - ANNOTATIONS - KEYS[kind]
    if unknown:
        raise reject(f"{where}.{min(unknown)}", f"unsupported strict schema keyword for {kind}")
    if any(not isinstance(schema[key], str) for key in ANNOTATIONS.intersection(schema)):
        raise reject(where, "title and description must be strings")
    if kind == "object":
        _check_object(where, schema)
    if kind == "array":
        _check_schema(f"{where}.items", schema.get("items"))
    if kind == "integer":
        _check_bounds(where, schema)
    if "pattern" in schema:
        _check_pattern(where, schema)
    if "enum" in schema:
        _check_enum(f"{where}.enum", schema["enum"])


def _check_pattern(where: str, schema: dict) -> None:
    text = schema["pattern"]
    match = PATTERN.fullmatch(text) if isinstance(text, str) else None
    if not match or "enum" in schema or int(match[1]) > int(match[2]):
        raise reject(f"{where}.pattern", "expected one bounded ASCII class between anchored literals, without enum")


def _check_bounds(where: str, schema: dict) -> None:
    for key in ("minimum", "maximum"):
        if key in schema and type(schema[key]) is not int:
            raise reject(f"{where}.{key}", "expected an integer bound")
    if "minimum" in schema and "maximum" in schema and schema["minimum"] > schema["maximum"]:
        raise reject(f"{where}.maximum", "maximum is less than minimum")


def _check_object(where: str, schema: dict) -> None:
    properties = schema.get("properties")
    required = schema.get("required", [])
    if schema.get("additionalProperties") is not False:
        raise reject(f"{where}.additionalProperties", "strict objects must set additionalProperties to false")
    if not isinstance(properties, dict):
        raise reject(f"{where}.properties", "strict objects must declare their properties")
    if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
        raise reject(f"{where}.required", "expected a list of property names")
    if len(required) != len(properties) or set(required) != properties.keys():
        raise reject(f"{where}.required", "strict objects must require every property exactly once")
    for name, child in properties.items():
        _check_schema(f"{where}.properties.{name}", child)


def _check_enum(where: str, values: object) -> None:
    if not isinstance(values, list) or not values or not all(isinstance(value, str) for value in values):
        raise reject(where, "strict string enums require a non-empty list of strings")
    if len(set(values)) != len(values):
        raise reject(where, "expected unique values")


def literals(schema: dict) -> Iterator[str]:
    """Names and enum values whose literal generation a character policy might prevent."""
    yield from schema.get("enum", ())
    if "items" in schema:
        yield from literals(schema["items"])
    for name, child in schema.get("properties", {}).items():
        yield name
        yield from literals(child)


def _unique_keys(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate argument key")
    return result


def valid_arguments(schema: dict, arguments: str) -> bool:
    try:
        value = json.loads(arguments, object_pairs_hook=_unique_keys)
        return _matches(schema, value)
    except (ValueError, RecursionError):
        return False


def _matches(schema: dict, value: object) -> bool:
    kind = schema["type"]
    if kind == "object":
        properties = schema["properties"]
        return (isinstance(value, dict) and properties.keys() == value.keys()
                and all(_matches(child, value[name]) for name, child in properties.items()))
    if kind == "array":
        return isinstance(value, list) and all(_matches(schema["items"], item) for item in value)
    if isinstance(value, bool):
        return kind == "boolean"
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if not isinstance(value, VALUE_TYPES[kind]):
        return False
    if kind == "integer":
        return schema.get("minimum", value) <= value <= schema.get("maximum", value)
    if "pattern" in schema:
        return re.fullmatch(schema["pattern"], value) is not None
    return "enum" not in schema or value in schema["enum"]
