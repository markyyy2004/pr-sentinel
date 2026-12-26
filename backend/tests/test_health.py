import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import inspect

from app.config import Settings
from app.main import create_app
from app.models.schemas import Finding, LLMReviewOutput


@pytest.fixture
def client(tmp_path):
    settings = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    with TestClient(create_app(settings)) as c:
        yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "app": "PR Sentinel", "database": "ok"}


def test_tables_created(client):
    engine = client.app.state.engine

    async def _tables():
        async with engine.connect() as conn:
            return await conn.run_sync(lambda c: inspect(c).get_table_names())

    tables = client.portal.call(_tables)
    assert {"reviews", "findings"} <= set(tables)


VALID = dict(
    file_path="app/x.py", line_start=3, line_end=4, category="bug", severity="high",
    confidence=0.9, title="t", explanation="e", suggested_fix="f", source="llm",
)


def test_finding_valid():
    out = LLMReviewOutput.model_validate_json(json.dumps({"findings": [VALID]}))
    assert out.findings[0].line_end == 4


@pytest.mark.parametrize(
    "override",
    [
        {"category": "style"},
        {"confidence": 1.5},
        {"line_end": 1},
        {"line_start": "3"},  # strict: no coercion
        {"extra_field": 1},
    ],
)
def test_finding_rejects_invalid(override):
    with pytest.raises(ValidationError):
        Finding.model_validate_json(json.dumps({**VALID, **override}))
