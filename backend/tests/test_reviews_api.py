from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from tests.fakes import DIFF, MALFORMED_DIFF, PATH, SOURCE, FakeLLMClient, finding_json

SECURITY_L6 = finding_json(
    line_start=6,
    line_end=6,
    category="security",
    severity="critical",
    confidence=0.95,
    title="Command injection via shell=True",
)


@pytest.fixture
def llm() -> FakeLLMClient:
    return FakeLLMClient({"bug": [finding_json()], "security": [SECURITY_L6]})


@pytest.fixture
async def api(tmp_path, llm):
    settings = Settings(
        _env_file=None,
        llm_model="test-model",
        llm_api_key="k",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api.db'}",
    )
    app = create_app(settings, llm_client=llm)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


async def analyze(api: AsyncClient, **body: Any) -> dict[str, Any]:
    resp = await api.post("/api/reviews/analyze", json={"raw_diff": DIFF, **body})
    assert resp.status_code == 201, resp.text
    return resp.json()


# -------------------------------------------------------------------- analyze


async def test_analyze_returns_full_review(api, llm):
    data = await analyze(api, title="Add login", source_files={PATH: SOURCE})

    assert data["run"]["id"] >= 1
    assert data["run"]["title"] == "Add login"
    assert data["run"]["verdict"] == data["verdict"] == "REQUEST_CHANGES"
    assert data["run"]["created_at"].endswith(("+00:00", "Z"))

    findings = {f["line_start"]: f for f in data["findings"]}
    assert findings[6]["source"] == "hybrid"  # bandit B602 + LLM security finding
    assert findings[7]["source"] == "llm"
    assert all(isinstance(f["id"], int) and f["feedback"] is None for f in data["findings"])

    stats = data["grounding_stats"]
    assert stats == data["telemetry"]["grounding"]
    assert stats["raw_llm_count"] == 2
    assert stats["final_count"] == len(data["findings"])

    tele = data["telemetry"]
    assert tele["model"] == "test-model"
    assert tele["input_tokens"] == 300 and tele["output_tokens"] == 60
    assert tele["latency_ms"] >= 0

    assert data["raw_diff"] == DIFF
    (file,) = data["diff"]["files"]
    assert file["file_path"] == PATH
    assert file["hunks"][0]["added_lines"] == [1, 2, 3, 4, 5, 6, 7]
    assert len(llm.calls) == 3


async def test_analyze_flags_disable_static_and_grounding(api):
    data = await analyze(api, enable_static=False, enable_grounding=False)
    tele = data["telemetry"]
    assert tele["enable_static"] is False and tele["enable_grounding"] is False
    assert data["grounding_stats"]["raw_static_count"] == 0
    assert {f["source"] for f in data["findings"]} == {"llm"}


async def test_analyze_empty_diff_approves(api, llm):
    resp = await api.post("/api/reviews/analyze", json={"raw_diff": ""})
    assert resp.status_code == 201
    assert resp.json()["verdict"] == "APPROVE"
    assert resp.json()["findings"] == []
    assert llm.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"title": "no diff"},
        {"raw_diff": DIFF, "unexpected": 1},
        {"raw_diff": 123},
        {"raw_diff": DIFF, "source_files": ["not", "a", "dict"]},
    ],
)
async def test_analyze_rejects_bad_body(api, body):
    resp = await api.post("/api/reviews/analyze", json=body)
    assert resp.status_code == 422


async def test_analyze_malformed_diff_is_422(api):
    resp = await api.post("/api/reviews/analyze", json={"raw_diff": MALFORMED_DIFF})
    assert resp.status_code == 422
    assert "Invalid unified diff" in resp.json()["detail"]


# ----------------------------------------------------------------- list/get


async def test_list_reviews_paginates_newest_first(api):
    ids = [
        (await analyze(api, title=f"run {i}", enable_static=False))["run"]["id"] for i in range(3)
    ]

    page1 = (await api.get("/api/reviews", params={"page": 1, "page_size": 2})).json()
    page2 = (await api.get("/api/reviews", params={"page": 2, "page_size": 2})).json()
    assert page1["total"] == page2["total"] == 3
    assert (page1["page"], page1["page_size"]) == (1, 2)
    assert [r["id"] for r in page1["items"]] + [r["id"] for r in page2["items"]] == ids[::-1]

    item = page1["items"][0]
    assert item["title"] == "run 2"
    assert item["verdict"] == "REQUEST_CHANGES"
    assert item["finding_count"] == 2
    assert item["severity_counts"] == {"critical": 1, "high": 1}
    assert item["category_counts"] == {"bug": 1, "security": 1}
    assert item["model"] == "test-model"
    assert "raw_diff" not in item


async def test_list_reviews_empty_and_validation(api):
    resp = await api.get("/api/reviews")
    assert resp.json() == {"items": [], "total": 0, "page": 1, "page_size": 20}
    assert (await api.get("/api/reviews", params={"page": 0})).status_code == 422
    assert (await api.get("/api/reviews", params={"page_size": 101})).status_code == 422


async def test_get_review_details_with_feedback(api):
    created = await analyze(api, title="detail")
    run_id = created["run"]["id"]
    finding_id = created["findings"][0]["id"]
    await api.post(
        f"/api/findings/{finding_id}/feedback", json={"verdict": "helpful", "note": "nice"}
    )

    resp = await api.get(f"/api/reviews/{run_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run"]["title"] == "detail"
    assert data["raw_diff"] == DIFF
    assert data["diff"] == created["diff"]
    assert data["telemetry"] == created["telemetry"]
    assert data["grounding_stats"] == created["grounding_stats"]
    by_id = {f["id"]: f for f in data["findings"]}
    assert by_id[finding_id]["feedback"]["verdict"] == "helpful"
    assert by_id[finding_id]["feedback"]["note"] == "nice"
    assert [f["id"] for f in data["findings"]] == [f["id"] for f in created["findings"]]


async def test_get_review_404(api):
    assert (await api.get("/api/reviews/999")).status_code == 404


# ------------------------------------------------------------------ feedback


async def test_feedback_create_then_update(api):
    finding_id = (await analyze(api))["findings"][0]["id"]

    first = await api.post(f"/api/findings/{finding_id}/feedback", json={"verdict": "helpful"})
    assert first.status_code == 200
    fb = first.json()
    assert fb["finding_id"] == finding_id
    assert fb["verdict"] == "helpful" and fb["note"] is None

    second = await api.post(
        f"/api/findings/{finding_id}/feedback",
        json={"verdict": "false_positive", "note": "not reachable"},
    )
    assert second.status_code == 200
    updated = second.json()
    assert updated["id"] == fb["id"]  # one record per finding, updated in place
    assert updated["verdict"] == "false_positive"
    assert updated["note"] == "not reachable"
    assert updated["created_at"] == fb["created_at"]


async def test_feedback_404_for_missing_finding(api):
    resp = await api.post("/api/findings/12345/feedback", json={"verdict": "helpful"})
    assert resp.status_code == 404


@pytest.mark.parametrize("body", [{"verdict": "meh"}, {}, {"verdict": "helpful", "extra": True}])
async def test_feedback_rejects_bad_body(api, body):
    finding_id = (await analyze(api, enable_static=False))["findings"][0]["id"]
    resp = await api.post(f"/api/findings/{finding_id}/feedback", json=body)
    assert resp.status_code == 422


# --------------------------------------------------------------------- stats


async def test_stats_empty(api):
    data = (await api.get("/api/stats")).json()
    assert data["total_reviews"] == data["total_findings"] == 0
    assert data["feedback"] == {
        "total": 0,
        "helpful": 0,
        "false_positive": 0,
        "helpful_rate": None,
        "false_positive_rate": None,
    }


async def test_stats_aggregates_runs_and_feedback(api):
    # bandit B404 (L1, static) + B602 merged with the LLM (L6, hybrid) + LLM bug (L7)
    first = await analyze(api, source_files={PATH: SOURCE})
    await analyze(api, enable_static=False)  # llm + llm
    await api.post("/api/reviews/analyze", json={"raw_diff": ""})  # APPROVE, no findings

    ids = [f["id"] for f in first["findings"]]
    await api.post(f"/api/findings/{ids[0]}/feedback", json={"verdict": "helpful"})
    await api.post(f"/api/findings/{ids[1]}/feedback", json={"verdict": "false_positive"})

    data = (await api.get("/api/stats")).json()
    assert data["total_reviews"] == 3
    assert data["total_findings"] == 5
    assert data["verdicts"] == {"REQUEST_CHANGES": 2, "APPROVE": 1}
    assert data["findings_by_category"] == {"bug": 2, "security": 3}
    assert data["findings_by_source"] == {"hybrid": 1, "llm": 3, "static": 1}
    assert data["findings_by_severity"] == {"critical": 2, "high": 2, "low": 1}
    assert data["feedback"] == {
        "total": 2,
        "helpful": 1,
        "false_positive": 1,
        "helpful_rate": 0.5,
        "false_positive_rate": 0.5,
    }


# ---------------------------------------------------------------------- CORS


async def test_cors_allows_frontend_origin(api):
    resp = await api.options(
        "/api/reviews",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "http://localhost:3000"


@pytest.mark.parametrize("origin", ["http://localhost:3000", "http://127.0.0.1:3000"])
async def test_cors_allows_both_loopback_frontend_origins(api, origin):
    resp = await api.get("/api/reviews", headers={"Origin": origin})
    assert resp.headers["access-control-allow-origin"] == origin


async def test_cors_rejects_other_origin(api):
    resp = await api.get("/api/reviews", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in resp.headers
