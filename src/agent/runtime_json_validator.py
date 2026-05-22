"""JSON serialization validation for tool results.

Validates that arbitrary tool outputs can be safely serialized to JSON.
All validation failures raise ``JsonSerializationError``.
"""

import json
from typing import Any

from src.common.errors import JsonSerializationError


def validate_json_serializable(value: Any) -> None:
    """Verify *value* can be safely serialized to JSON.

    Raises ``JsonSerializationError`` if any part of *value* is not
    JSON-serializable (sets, bytes, custom objects, circular refs, etc.).
    """
    try:
        json.dumps(value, default=_json_fallback)
    except (TypeError, ValueError, OverflowError) as exc:
        raise JsonSerializationError(str(exc)) from exc


def _json_fallback(obj: Any) -> str:
    """Last-resort serializer: raise so the caller knows it's unrepresentable."""
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")