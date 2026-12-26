# PR Sentinel

**A hybrid AI pull-request reviewer that only comments on lines that exist in your diff.**

PR Sentinel combines deterministic static analysis (ruff, bandit, secret regexes) with a
three-pass LangGraph LLM reviewer, then runs every finding through a grounding layer
that drops hallucinated line numbers, merges duplicates, and applies a confidence floor
before anything reaches a developer. It reviews raw diffs, GitHub PR URLs, or live PRs via
an HMAC-verified webhook, and posts the result as a single atomic GitHub review.

```
FastAPI · Pydantic v2 (strict) · SQLAlchemy async · LangGraph · tree-sitter · Next.js 16 · Tailwind v4
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A1[Raw diff<br/>POST /api/reviews/analyze]
        A2[PR URL<br/>GitHub REST]
        A3[Webhook<br/>POST /webhooks/github]
    end

    A3 -->|HMAC-SHA256 verify<br/>X-GitHub-Delivery dedupe<br/>202 + background task| P
    A1 --> P
    A2 --> P

    subgraph P[Review pipeline · analyze_diff]
        direction LR
        D[parse_diff<br/>valid new-side lines] --> C[build_pr_context<br/>tree-sitter scopes +<br/>test coverage map]
        C --> S[Static scan<br/>ruff · bandit · secrets]
        C --> L
        subgraph L[LangGraph fan-out]
            L1[bug pass]
            L2[security pass]
            L3[test pass]
        end
        S --> G
        L --> G[Grounding<br/>1 drop off-diff lines<br/>2 static⇄LLM merge ±2 → hybrid<br/>3 confidence ≥ 0.65<br/>4 cap 8 / PR]
        G --> V[Verdict<br/>APPROVE · COMMENT ·<br/>REQUEST_CHANGES]
    end

    V --> DB[(SQLite / any<br/>async SQLAlchemy DB)]
    V --> GH[Atomic GitHub review<br/>inline comments +<br/>suggestion blocks]
    DB --> UI[Next.js dashboard<br/>annotated diff · history · feedback]
```

### Hybrid pipeline, stage by stage

| Stage | Module | What it guarantees |
|---|---|---|
| **Parse** | `services/diff_parser.py` | Unified diff → per-file hunks with the exact set of valid new-side line numbers and GitHub diff `position`s. Binary, lock and minified files are skipped. |
| **Context** | `services/context_builder.py` | tree-sitter finds the enclosing function/class signatures and docstrings for each hunk (line-window fallback otherwise), and a PR-level map of which source files had **no** test changes. |
| **Static** | `services/static_scanner.py` | ruff (`F`, `B`, `S`) + bandit run on the changed files in a sandboxed temp dir; secret regexes run on added lines. Only issues on diff lines survive. Each tool fails soft. |
| **LLM** | `services/llm_reviewer.py` | Three concurrent LangGraph passes (bug / security / missing-test) against any OpenAI-compatible endpoint. Replies are validated with `LLMReviewOutput.model_validate_json` (`extra="forbid", strict=True`) and get one corrective retry. Free-form text is never parsed. |
| **Grounding** | `services/grounding.py` | Drop findings off the diff → dedupe LLM vs LLM → merge static + LLM within ±2 lines into `source=hybrid` → drop confidence < 0.65 → keep the top 8 by severity, then confidence. Every stage is counted (`GroundingStats`). |
| **Verdict + persist** | `services/review_pipeline.py` | `REQUEST_CHANGES` on any critical/high bug or security finding. Runs, findings, telemetry (tokens, per-stage latency, drop counts) and user feedback are stored. |

## Key engineering guarantees

- **Line grounding, enforced.** A finding is published only if its start line is an
  added or context line on the new side of a hunk, and its range is trimmed to the
  contiguous valid run. The eval suite checks this on every run: the valid-line
  grounding rate is 100% with grounding on.
- **Strict structured outputs.** Every LLM response is parsed into strict Pydantic v2
  models. A provider that rejects `json_object` mode (e.g. Groq's
  `json_validate_failed`) gets one retry without it, and the extracted object is still
  validated strictly.
- **HMAC-verified async webhooks.** `X-Hub-Signature-256` is checked in constant time
  over the raw body before any parsing. The review runs as a background task, so
  GitHub gets a `202` within its timeout.
- **Delivery idempotency.** Every `X-GitHub-Delivery` id is recorded under a unique
  constraint. Redeliveries and concurrent duplicates get `duplicate` and never
  trigger a second review or a duplicate set of PR comments.
- **tree-sitter AST context.** The model sees which function or class a change sits
  in (signature, decorators, docstring), not just a raw line window.
- **Precise dedup.** Two LLM findings are merged only if they share a category, sit
  within ±2 lines, *and* overlap or have similar titles (token Jaccard ≥ 0.35), so
  two separate bugs on adjacent lines are both reported.
- **Hybrid corroboration.** When static analysis and the LLM flag the same spot, the
  merged `hybrid` finding keeps static's exact location and the LLM's explanation and
  fix. The ablation shows this recovering true positives that the LLM alone reports
  below the confidence floor.
- **Atomic GitHub reviews.** All inline comments, including ```` ```suggestion ````
  blocks where the fix is plain code, are posted in one review request with the
  verdict.

## Quickstart

### Local

```bash
cp .env.example .env              # set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL (any OpenAI-compatible API)

# Backend (Python 3.12)
cd backend
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # macOS/Linux: .venv/bin/pip
.venv/Scripts/uvicorn app.main:app --reload # http://127.0.0.1:8000/docs

# Frontend (Node 22+)
cd ../frontend
npm install
npm run dev                                 # http://localhost:3000
```

### Docker

```bash
cp .env.example .env
docker compose up --build
# Dashboard → http://localhost:3000     API → http://localhost:8000/docs
```

The backend stores its SQLite database in the `sentinel-data` volume. The dashboard
calls the API from the browser at `http://localhost:8000`; change the
`NEXT_PUBLIC_API_URL` build arg in `docker-compose.yml` to deploy it elsewhere.

### Try it

```bash
curl -s localhost:8000/api/reviews/analyze -H 'content-type: application/json' \
  -d "{\"raw_diff\": $(python -c 'import json;print(json.dumps(open("evals/dataset/sec_shell_injection.diff").read()))')}"
```

Or paste a GitHub PR URL into the dashboard. To review PRs automatically, point a
GitHub webhook (`pull_request` events, JSON, with your `GITHUB_WEBHOOK_SECRET`) at
`/webhooks/github`.

## Evaluation and ablation

`evals/` holds an offline benchmark: 12 realistic diff fixtures with ground truth.

| Set | Fixtures | Measures |
|---|---|---|
| Bug | None dereference, off-by-one pagination, mutable default argument | bug recall |
| Security | f-string SQL injection, hardcoded AWS keys, `shell=True` + path traversal | security recall |
| Missing test | discount tiers, refund eligibility, rate-limit precedence (no test changes) | missing-test recall |
| Clean control | slugify, retry backoff, feature-flag parsing (all well-tested) | **false-positive rate** |

```bash
backend/.venv/Scripts/python evals/run_eval.py --mode full       # production config
backend/.venv/Scripts/python evals/run_eval.py --mode compare    # full vs no-static vs raw-llm
backend/.venv/Scripts/python evals/run_eval.py --mode compare --dry-run   # mock LLM, $0, used in CI
```

The ablation is paired: the LLM prompts never see static findings, so the LLM runs once
per fixture (3 calls, not 9) and all three modes are scored on that same output. Live
runs save each fixture's raw LLM output to `evals/.llm_cache.json` (gitignored) as it
finishes, so an interrupted or rate-limited run resumes where it stopped (`--cache PATH`
to move it, `--no-cache` to skip it). Progress lines go to stderr.

Each run prints a Markdown scorecard and writes `evals/latest_report.json`, which has
per-category recall, precision, the clean-PR false-positive rate (share of controls
with any critical/high finding), valid-line grounding rate, mean latency, token totals,
and the grounding drop counters.

| Mode | Static | Grounding |
|---|---|---|
| `full` | ✅ | ✅ |
| `no-static` | ❌ | ✅ |
| `raw-llm` | ❌ | ❌ |

### Live ablation results

<!-- EVAL_TABLE:START -->
Live run: model `qwen/qwen3.8-27b` on Groq, 12 fixtures, 0 LLM pass errors, generated
2026-12-26 (`evals/run_eval.py --mode compare`; all three modes are scored on the same LLM output).

| Metric | `full` | `no-static` | `raw-llm` |
|---|---|---|---|
| Recall: Bug | 100.0% (4/4) | 100.0% (4/4) | 100.0% (4/4) |
| Recall: Security | 100.0% (5/5) | 80.0% (4/5) | 80.0% (4/5) |
| Recall: Missing Test | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |
| Overall recall | 100.0% | 91.7% | 91.7% |
| Precision | 54.5% (12/22) | 55.0% (11/20) | 55.0% (11/20) |
| Clean-PR false-positive rate | 0.0% (0/3) | 0.0% (0/3) | 0.0% (0/3) |
| Findings on clean PRs | 1 | 1 | 1 |
| Valid-line grounding rate | 100.0% | 100.0% | 100.0% |
| Mean latency (s) | 33.20 | 33.20 | 33.20 |
| Total tokens | 59,129 | 59,129 | 59,129 |
| dropped_ungrounded_count | 0 | 0 | 0 |
| deduped_count | 5 | 0 | 0 |
| dropped_low_confidence_count | 0 | 0 | 0 |

**Key findings**

- **Hybrid static + LLM raised security recall from 80.0% to 100.0%.** In
  `sec_hardcoded_secret` the LLM reported the hardcoded AWS credentials on L12 but missed
  the hardcoded secret access key on L13, which the static scan caught. Grounding merged 5
  overlapping static/LLM findings into single `hybrid` comments.
- **No blocking false positives on clean PRs:** 0.0% (0/3) of clean controls got a
  critical/high finding, and 100.0% of emitted findings sit on valid diff lines.
- **Unthrottled latency is about 2.7s per PR** (`bug_none_deref`: 2.67s with no
  rate-limit waits). The 33.20s eval average includes the pauses
  forced by Groq's free-tier 8,000 tokens-per-minute limit.
<!-- EVAL_TABLE:END -->

<details>
<summary>Harness check (<code>--dry-run</code>, canned LLM replies, real static analysis)</summary>

These numbers come from scripted LLM replies that deliberately include hallucinated
line numbers, low-confidence noise, cross-pass duplicates and one missed bug. They
show what each pipeline stage removes. They do **not** measure model quality.

| Metric | `full` | `no-static` | `raw-llm` |
|---|---|---|---|
| Recall: Bug | 100.0% (4/4) | 75.0% (3/4) | 75.0% (3/4) |
| Recall: Security | 100.0% (5/5) | 60.0% (3/5) | 80.0% (4/5) |
| Recall: Missing Test | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |
| Precision | 75.0% (12/16) | 75.0% (9/12) | 45.5% (10/22) |
| Clean-PR false-positive rate | 0.0% (0/3) | 0.0% (0/3) | 33.3% (1/3) |
| Valid-line grounding rate | **100.0%** | **100.0%** | 81.8% |
| dropped_ungrounded_count | 4 | 4 | 0 |
| deduped_count | 4 | 0 | 0 |
| dropped_low_confidence_count | 5 | 6 | 0 |

Static analysis is what lifts `full` to 100% recall: ruff B006 catches the mutable
default the mock LLM misses, and ruff S608 backs up an SQL-injection report the LLM
alone gives below the confidence floor. Bandit and ruff `S` rules don't run on test
files; the secret scanner still does.
</details>

## Repository layout

```
backend/   FastAPI app: api/ (REST + webhooks), services/ (pipeline stages), models/, tests/
frontend/  Next.js App Router dashboard: analyzer, annotated diff viewer, history + stats
evals/     dataset/*.diff + *.py, ground_truth.json, mock_responses.json, run_eval.py
```

## Development

```bash
cd backend
.venv/Scripts/python -m pytest        # includes tests/test_eval_harness.py (dry-run benchmark)
.venv/Scripts/python -m ruff check . ../evals
```
