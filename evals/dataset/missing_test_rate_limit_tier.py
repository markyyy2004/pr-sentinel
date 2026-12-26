"""Per-user API rate limits."""

from __future__ import annotations

from dataclasses import dataclass

from app.models import User


@dataclass(frozen=True)
class RateLimit:
    requests: int
    per_seconds: int


PLAN_LIMITS: dict[str, RateLimit] = {
    "free": RateLimit(60, 60),
    "pro": RateLimit(600, 60),
    "team": RateLimit(3000, 60),
}


def resolve_rate_limit(user: User) -> RateLimit | None:
    """Effective limit for ``user``; ``None`` means unlimited."""
    if user.is_staff:
        return None
    if user.organization and user.organization.custom_rate_limit:
        return user.organization.custom_rate_limit
    limit = PLAN_LIMITS.get(user.plan, PLAN_LIMITS["free"])
    if user.is_trial:
        return RateLimit(limit.requests // 2, limit.per_seconds)
    return limit
