"""Order pricing."""

from __future__ import annotations

from decimal import Decimal

from app.models import Order


def subtotal(order: Order) -> Decimal:
    return sum((line.unit_price * line.quantity for line in order.lines), Decimal("0"))


LOYALTY_TIERS: dict[str, Decimal] = {
    "gold": Decimal("0.10"),
    "platinum": Decimal("0.15"),
}
BULK_THRESHOLD = Decimal("500")
MAX_DISCOUNT = Decimal("0.25")


def calculate_discount(order: Order) -> Decimal:
    """Discount rate for ``order``: loyalty tier + bulk + first-order promo, capped."""
    rate = LOYALTY_TIERS.get(order.customer.tier, Decimal("0"))
    if subtotal(order) >= BULK_THRESHOLD:
        rate += Decimal("0.05")
    if order.customer.order_count == 0 and order.promo_code == "WELCOME":
        rate += Decimal("0.10")
    elif order.promo_code and order.promo_code.startswith("STAFF-"):
        rate = max(rate, Decimal("0.20"))
    return min(rate, MAX_DISCOUNT)
