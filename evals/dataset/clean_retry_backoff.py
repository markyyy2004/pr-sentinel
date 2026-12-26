"""Retry policy for outbound HTTP calls."""

from __future__ import annotations

import random


def compute_backoff(
    attempt: int,
    *,
    base: float = 0.5,
    cap: float = 30.0,
    rng: random.Random | None = None,
) -> float:
    """Full-jitter exponential backoff (seconds) for 0-indexed ``attempt``."""
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    if base <= 0 or cap <= 0:
        raise ValueError("base and cap must be positive")
    ceiling = min(cap, base * (2**attempt))
    return (rng or random.Random()).uniform(0, ceiling)  # noqa: S311 - jitter, not crypto
