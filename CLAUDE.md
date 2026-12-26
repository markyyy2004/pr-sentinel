# PR Sentinel

Full-stack AI code / PR reviewer.

## Layout (monorepo)
- `backend/` — Python 3.12, FastAPI, Pydantic v2, SQLAlchemy (async), LangGraph. Virtualenv at `backend/.venv`.
- `frontend/` — Next.js (App Router), TypeScript, Tailwind.

## LLM output rules
- All LLM responses must use strict Pydantic v2 structured outputs (`model_config = ConfigDict(extra="forbid", strict=True)`). Never parse free-form LLM text.

## Finding schema
Every finding must have:
`file_path`, `line_start`, `line_end`,
`category` (bug | security | missing_test | maintainability),
`severity` (critical | high | medium | low),
`confidence` (0.0–1.0), `title`, `explanation`, `suggested_fix`,
`source` (static | llm | hybrid).
The canonical model is `Finding` in `backend/app/models/schemas.py`.

## Grounding rules
- Never comment on lines outside the PR diff's valid new-file lines (added/context lines on the new side of a hunk).
- Deduplicate LLM vs static findings on the same file within ±2 lines (merge into `source=hybrid`).
- Drop findings with confidence < 0.65, then cap at 8 findings per PR (highest severity, then confidence, first).

## Testing
- Always write pytest unit tests for every service.
- Run pytest after every change: `cd backend && .venv/Scripts/python -m pytest` (Windows) / `.venv/bin/python -m pytest`.
