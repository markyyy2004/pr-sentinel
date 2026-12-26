"""Small text helpers."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_NON_SLUG = re.compile(r"[^a-z0-9]+")


def normalize_whitespace(value: str) -> str:
    return _WS.sub(" ", value).strip()


def slugify(value: str, max_length: int = 60) -> str:
    """URL-safe slug: ASCII-folded, lower-case, hyphen-separated, length-capped."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    slug = _NON_SLUG.sub("-", ascii_value.lower()).strip("-")
    return slug[:max_length].rstrip("-")
