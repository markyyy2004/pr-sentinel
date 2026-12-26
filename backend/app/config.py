"""Application settings loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(_ROOT_ENV, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PR Sentinel"

    llm_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = ""

    github_token: SecretStr = SecretStr("")
    github_webhook_secret: SecretStr = SecretStr("")
    github_api_url: str = "https://api.github.com"

    database_url: str = "sqlite+aiosqlite:///./pr_sentinel.db"

    # The Next.js dashboard (frontend/) on its dev/prod port, by either loopback name.
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # Grounding / filtering rules (see CLAUDE.md)
    max_findings_per_pr: int = Field(default=8, ge=1)
    min_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    dedup_line_window: int = Field(default=2, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
