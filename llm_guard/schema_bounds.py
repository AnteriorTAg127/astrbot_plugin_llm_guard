"""Configuration schema bounds loaded from ``_conf_schema.json``.

Single source of truth for integer min/max limits shared by the runtime
:class:`~llm_guard.config.Config` view and the Web API config updater.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["INT_BOUNDS", "SCHEMA_PATH"]

_SCHEMA_FILENAME = "_conf_schema.json"
SCHEMA_PATH = Path(__file__).resolve().parent.parent / _SCHEMA_FILENAME


def _load_int_bounds() -> dict[str, tuple[int, int]]:
    """Load ``(minimum, maximum)`` for every integer key in the config schema.

    Returns:
        Mapping of integer config key to its inclusive ``(minimum, maximum)``.
        Missing bounds default to ``(0, 0)``; invalid schema entries are ignored.
    """
    try:
        with open(SCHEMA_PATH, encoding="utf-8") as fh:
            schema: dict[str, Any] = json.load(fh)
    except (OSError, ValueError, TypeError):
        return {}
    bounds: dict[str, tuple[int, int]] = {}
    for key, spec in schema.items():
        if not isinstance(spec, dict) or spec.get("type") != "int":
            continue
        low = spec.get("minimum")
        high = spec.get("maximum")
        if isinstance(low, bool) or isinstance(high, bool):
            continue
        if isinstance(low, int) and isinstance(high, int) and low <= high:
            bounds[key] = (low, high)
    return bounds


INT_BOUNDS: dict[str, tuple[int, int]] = _load_int_bounds()
