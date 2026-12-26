"""Environment-driven feature flags."""

from __future__ import annotations

import os
from collections.abc import Mapping

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off", ""})


def parse_bool(raw: str, *, default: bool = False) -> bool:
    """Parse a boolean env value; unrecognised values fall back to ``default``."""
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def feature_enabled(name: str, env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return parse_bool(source.get(f"FEATURE_{name.upper()}", ""))
