"""Order persistence (asyncpg)."""

from __future__ import annotations

from asyncpg import Connection

from app.models import Order


class OrderRepository:
    def __init__(self, conn: Connection) -> None:
        self.conn = conn

    async def get(self, order_id: int) -> Order | None:
        row = await self.conn.fetchrow("SELECT * FROM orders WHERE id = $1", order_id)
        return Order.from_row(row) if row else None

    async def search_by_email(self, email: str, status: str = "paid") -> list[Order]:
        """Support-dashboard search: every order placed with ``email``."""
        query = (
            f"SELECT * FROM orders WHERE customer_email = '{email}' "
            f"AND status = '{status}' ORDER BY created_at DESC"
        )
        rows = await self.conn.fetch(query)
        return [Order.from_row(r) for r in rows]
