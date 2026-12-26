# PR Sentinel — dashboard

Next.js (App Router, Cache Components) + TypeScript + Tailwind v4 UI for the FastAPI backend in `../backend`.

```bash
npm install
cp .env.example .env.local   # optional: NEXT_PUBLIC_API_URL (default http://127.0.0.1:8000)
npm run dev                  # http://localhost:3000
```

The backend's default CORS origins allow `http://localhost:3000` and `http://127.0.0.1:3000`.

| Route | What it does |
| --- | --- |
| `/` | Analyzer: raw diff (with 3 one-click samples) or GitHub PR URL, plus `enable_static` / `enable_grounding` pipeline controls |
| `/reviews/[id]` | Verdict, telemetry and grounding funnel, filter chips, unified diff with inline finding cards and feedback |
| `/history` | KPIs from `GET /api/stats` and the paginated run table from `GET /api/reviews` |

API types in `src/lib/types.ts` mirror `backend/app/api/schemas.py`; the typed client is `src/lib/api.ts`.

Checks: `npm run lint`, `npx tsc --noEmit`, `npm run build`.
