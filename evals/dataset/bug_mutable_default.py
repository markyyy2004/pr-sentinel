"""Outbound notification queueing."""

from __future__ import annotations

import logging

from app.queue import enqueue

logger = logging.getLogger(__name__)


def send_welcome(user_id: int) -> None:
    enqueue("welcome_email", {"user_id": user_id})


def queue_notification(
    user_id: int, message: str, recipients: list[str] = []
) -> list[str]:
    """Queue ``message`` for ``user_id`` plus any extra recipients (e.g. team admins)."""
    recipients.append(f"user:{user_id}")
    for recipient in recipients:
        enqueue("notification", {"to": recipient, "message": message})
    logger.info("queued %d notifications", len(recipients))
    return recipients
