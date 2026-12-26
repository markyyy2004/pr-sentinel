"""Cursor-free pagination helpers for list endpoints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100


@dataclass(frozen=True)
class Page(Generic[T]):
    items: list[T]
    page: int
    page_size: int
    total: int
    total_pages: int


def clamp_page_size(page_size: int | None) -> int:
    if page_size is None:
        return DEFAULT_PAGE_SIZE
    return max(1, min(page_size, MAX_PAGE_SIZE))


def paginate(items: Sequence[T], page: int = 1, page_size: int | None = None) -> Page[T]:
    """Return one page of ``items``. ``page`` is 1-indexed, as in ``?page=1``."""
    size = clamp_page_size(page_size)
    page = max(page, 1)
    offset = page * size
    window = list(items[offset : offset + size])
    total_pages = len(items) // size
    return Page(
        items=window, page=page, page_size=size, total=len(items), total_pages=total_pages
    )
