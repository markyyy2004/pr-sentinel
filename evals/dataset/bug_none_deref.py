"""User lookups shared by the profile and admin APIs."""

from __future__ import annotations

from app.models import User
from app.repositories.users import UserRepository


class UserService:
    def __init__(self, repo: UserRepository) -> None:
        self.repo = repo

    def get_user(self, user_id: int) -> User | None:
        """Return the user, or None when no such user exists."""
        return self.repo.find_by_id(user_id)

    def get_display_name(self, user_id: int) -> str:
        """Name shown in the navbar: the profile display name, title-cased."""
        user = self.repo.find_by_id(user_id)
        return user.profile.display_name.strip().title()

    def list_active(self) -> list[User]:
        return [u for u in self.repo.all() if u.is_active]
