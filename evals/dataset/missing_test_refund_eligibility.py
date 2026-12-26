"""Refund workflows."""

from __future__ import annotations

from datetime import datetime, timedelta

from app.models import Order, OrderStatus

REFUND_WINDOW = timedelta(days=30)

DIGITAL_REFUND_WINDOW = timedelta(days=14)


def is_refund_eligible(order: Order, now: datetime) -> tuple[bool, str]:
    """Return (eligible, reason) for a customer-initiated refund request."""
    if order.status in (OrderStatus.REFUNDED, OrderStatus.CANCELLED):
        return False, "already closed"
    if order.status is not OrderStatus.DELIVERED:
        return True, "not yet delivered"
    window = DIGITAL_REFUND_WINDOW if order.is_digital else REFUND_WINDOW
    if order.is_digital and order.download_count > 0:
        return False, "digital goods already downloaded"
    if now - order.delivered_at > window:
        return False, "outside refund window"
    return True, "within refund window"
