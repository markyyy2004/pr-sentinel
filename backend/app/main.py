"""FastAPI application entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api.reviews import router as reviews_router
from app.api.webhooks import router as webhooks_router
from app.config import Settings, get_settings
from app.models.db import init_db, make_engine, make_sessionmaker
from app.models.schemas import HealthResponse
from app.services.github_client import GitHubClient


def create_app(
    settings: Settings | None = None,
    *,
    llm_client: Any | None = None,
    github_client: GitHubClient | None = None,
) -> FastAPI:
    """Build the app. ``llm_client`` overrides the OpenAI-compatible client and
    ``github_client`` the GitHub REST client (tests)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.database_url)
        await init_db(engine)
        app.state.engine = engine
        app.state.sessionmaker = make_sessionmaker(engine)
        owned_github: GitHubClient | None = None
        if getattr(app.state, "github_client", None) is None:
            owned_github = GitHubClient(
                settings.github_token.get_secret_value() or None,
                base_url=settings.github_api_url,
            )
            app.state.github_client = owned_github
        try:
            yield
        finally:
            if owned_github is not None:
                await owned_github.aclose()
                app.state.github_client = None
            await engine.dispose()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.settings = settings
    app.state.llm_client = llm_client
    app.state.github_client = github_client
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(reviews_router)
    app.include_router(webhooks_router)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        db_status = "ok"
        try:
            async with request.app.state.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except Exception:
            db_status = "error"
        return HealthResponse(status="ok", app=settings.app_name, database=db_status)

    return app


app = create_app()
