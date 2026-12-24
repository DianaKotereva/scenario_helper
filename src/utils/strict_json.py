"""Parse complete structured responses without reconstructing missing data."""
import json
from typing import Any


def _unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def strict_object(text: str) -> dict[str, Any]:
    value = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a complete JSON object")
    return value
