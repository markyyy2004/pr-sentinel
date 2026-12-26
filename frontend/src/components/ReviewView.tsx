"use client";

import Link from "next/link";
import { use, useCallback, useMemo, useState, type ReactNode } from "react";
import { ApiError, api } from "@/lib/api";
import { findingAnchorId } from "@/lib/diff";
import { useLoad } from "@/lib/useLoad";
import {
  CATEGORY_LABEL,
  SEVERITY_LABEL,
  SEVERITY_RANK,
  SOURCE_LABEL,
  cx,
  formatMs,
  formatNumber,
} from "@/lib/format";
import {
  CATEGORIES,
  SEVERITIES,
  SOURCES,
  type Category,
  type FeedbackRead,
  type FindingRead,
  type ReviewDetail,
  type Severity,
  type Source,
} from "@/lib/types";
import { DiffFile } from "./DiffViewer";
import { FindingCard } from "./FindingCard";
import { Timestamp } from "./Timestamp";
import {
  CATEGORY_STYLE,
  Card,
  ErrorBanner,
  SEVERITY_STYLE,
  SOURCE_BAR,
  Skeleton,
  SourceBadge,
  VerdictBadge,
} from "./ui";

// ---------------------------------------------------------------- loader

export function ReviewLoader({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const { data: review, error, loading, retry } = useLoad((signal) => api.getReview(id, signal), [id]);

  if (error) {
    const notFound = error instanceof ApiError && (error.status === 404 || error.status === 422);
    return (
      <div className="mx-auto max-w-2xl space-y-4 py-10">
        {notFound ? (
          <Card className="p-8 text-center">
            <h1 className="text-lg font-semibold">Review #{id} not found</h1>
            <p className="mt-1 text-sm text-muted">It may have been deleted, or the ID is wrong.</p>
            <Link href="/history" className="mt-4 inline-block text-sm text-accent hover:underline">
              ← Back to history
            </Link>
          </Card>
        ) : (
          <ErrorBanner error={error} onRetry={retry} />
        )}
      </div>
    );
  }
  if (loading || !review) return <ReviewSkeleton />;
  return <ReviewView key={review.run.id} review={review} />;
}

export function ReviewSkeleton() {
  return (
    <div className="space-y-6">
      <Skeleton className="h-8 w-80" />
      <Skeleton className="h-40 w-full" />
      <Skeleton className="h-12 w-full" />
      <div className="grid gap-6 lg:grid-cols-[1fr_300px]">
        <Skeleton className="h-96" />
        <Skeleton className="h-64" />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- view

type Filters = { severity: Set<Severity>; category: Set<Category>; source: Set<Source> };

const emptyFilters = (): Filters => ({ severity: new Set(), category: new Set(), source: new Set() });

function matches(f: FindingRead, filters: Filters): boolean {
  return (
    (filters.severity.size === 0 || filters.severity.has(f.severity)) &&
    (filters.category.size === 0 || filters.category.has(f.category)) &&
    (filters.source.size === 0 || filters.source.has(f.source))
  );
}

function countBy<K extends string>(items: FindingRead[], key: (f: FindingRead) => K): Partial<Record<K, number>> {
  const out: Partial<Record<K, number>> = {};
  for (const f of items) out[key(f)] = (out[key(f)] ?? 0) + 1;
  return out;
}

export function ReviewView({ review }: { review: ReviewDetail }) {
  const [findings, setFindings] = useState(review.findings);
  const [filters, setFilters] = useState<Filters>(emptyFilters);
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());

  const onFeedback = useCallback((findingId: number, feedback: FeedbackRead) => {
    setFindings((prev) => prev.map((f) => (f.id === findingId ? { ...f, feedback } : f)));
  }, []);

  const sorted = useMemo(
    () =>
      [...findings].sort(
        (a, b) =>
          SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity] ||
          b.confidence - a.confidence ||
          a.file_path.localeCompare(b.file_path) ||
          a.line_start - b.line_start,
      ),
    [findings],
  );
  const visible = useMemo(() => sorted.filter((f) => matches(f, filters)), [sorted, filters]);

  const diffPaths = useMemo(() => new Set(review.diff.files.map((f) => f.file_path)), [review.diff.files]);
  const byFile = useMemo(() => {
    const m = new Map<string, FindingRead[]>();
    for (const f of visible) m.set(f.file_path, [...(m.get(f.file_path) ?? []), f]);
    return m;
  }, [visible]);
  const totalByFile = useMemo(() => countBy(findings, (f) => f.file_path), [findings]);
  const orphaned = visible.filter((f) => !diffPaths.has(f.file_path));

  function jumpTo(f: FindingRead) {
    const expand = collapsed.has(f.file_path);
    if (expand) setCollapsed((prev) => new Set([...prev].filter((p) => p !== f.file_path)));
    // Wait a frame for an expanded file to render before scrolling.
    requestAnimationFrame(() => {
      const el = document.getElementById(findingAnchorId(f.id));
      if (!el) return;
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.classList.remove("flash");
      void el.offsetWidth; // restart the animation
      el.classList.add("flash");
    });
  }

  function toggleFile(path: string) {
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  }

  const filterActive = filters.severity.size + filters.category.size + filters.source.size > 0;

  return (
    <div className="space-y-6">
      <ReviewHeader review={review} findings={findings} />
      <TelemetryStrip review={review} findings={findings} />

      <FilterBar findings={findings} filters={filters} setFilters={setFilters} />

      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 space-y-4">
          {review.diff.files.length === 0 && (
            <Card className="p-8 text-center text-sm text-muted">This diff has no reviewable files.</Card>
          )}
          {review.diff.files.map((file) => (
            <DiffFile
              key={file.file_path}
              file={file}
              findings={byFile.get(file.file_path) ?? []}
              totalFindings={totalByFile[file.file_path] ?? 0}
              collapsed={collapsed.has(file.file_path)}
              onToggle={() => toggleFile(file.file_path)}
              onFeedback={onFeedback}
            />
          ))}

          {orphaned.length > 0 && (
            <Card className="space-y-3 border-amber-500/30 p-4">
              <p className="text-sm text-amber-300">
                {orphaned.length} finding{orphaned.length === 1 ? "" : "s"} reference files that are not in this diff.
              </p>
              {orphaned.map((f) => (
                <FindingCard key={f.id} finding={f} onFeedback={onFeedback} showLocation />
              ))}
            </Card>
          )}

          {review.diff.skipped.length > 0 && (
            <Card className="px-4 py-3">
              <p className="mb-2 text-xs font-medium text-muted">Skipped files</p>
              <ul className="space-y-1 font-mono text-xs text-faint">
                {review.diff.skipped.map((s) => (
                  <li key={s.file_path}>
                    {s.file_path} <span className="text-muted">· {s.reason}</span>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>

        <aside className="lg:sticky lg:top-20">
          <Card className="overflow-hidden">
            <div className="flex items-center justify-between border-b border-line px-4 py-3">
              <h2 className="text-sm font-semibold">Findings Summary</h2>
              <span className="font-mono text-xs text-muted">
                {filterActive ? `${visible.length}/${findings.length}` : findings.length}
              </span>
            </div>
            {visible.length === 0 ? (
              <p className="px-4 py-8 text-center text-sm text-muted">
                {findings.length === 0 ? "No findings — looks clean." : "No findings match the filters."}
              </p>
            ) : (
              <ol className="max-h-[calc(100vh-12rem)] divide-y divide-line overflow-y-auto">
                {visible.map((f) => (
                  <li key={f.id}>
                    <button
                      type="button"
                      onClick={() => jumpTo(f)}
                      className="group flex w-full items-start gap-2.5 px-4 py-2.5 text-left hover:bg-raised"
                    >
                      <span className={cx("mt-1.5 size-2 shrink-0 rounded-full", SEVERITY_STYLE[f.severity].dot)} />
                      <span className="min-w-0 flex-1">
                        <span className="line-clamp-2 text-[13px] leading-snug text-fg-soft group-hover:text-fg">
                          {f.title}
                        </span>
                        <span className="mt-1 flex items-center gap-2 text-[11px] text-faint">
                          <span className="truncate font-mono">
                            {f.file_path.split("/").pop()}:{f.line_start}
                          </span>
                          <span className={CATEGORY_STYLE[f.category]}>{CATEGORY_LABEL[f.category]}</span>
                          {f.feedback && (
                            <span className={f.feedback.verdict === "helpful" ? "text-emerald-400" : "text-red-400"}>
                              {f.feedback.verdict === "helpful" ? "✓" : "✕"}
                            </span>
                          )}
                        </span>
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            )}
          </Card>
        </aside>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- header

function ReviewHeader({ review, findings }: { review: ReviewDetail; findings: FindingRead[] }) {
  const { run } = review;
  const byCategory = countBy(findings, (f) => f.category);
  const bySeverity = countBy(findings, (f) => f.severity);
  const title = run.title || (run.repo_name && run.pr_number ? `${run.repo_name}#${run.pr_number}` : `Review #${run.id}`);

  return (
    <Card className="p-5">
      <div className="flex flex-col gap-5 lg:flex-row lg:items-start lg:justify-between">
        <div className="min-w-0">
          <div className="mb-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
            <Link href="/history" className="hover:text-fg">
              ← History
            </Link>
            <span className="font-mono">#{run.id}</span>
            <Timestamp iso={run.created_at} />
            {run.status !== "completed" && (
              <span className="rounded border border-line-strong px-1.5 font-mono uppercase">{run.status}</span>
            )}
          </div>
          <h1 className="text-xl font-semibold leading-tight tracking-tight break-words">{title}</h1>
          {run.repo_name && (
            <div className="mt-2 flex items-center gap-2 text-sm">
              <GitHubIcon />
              {run.pr_url ? (
                <a href={run.pr_url} target="_blank" rel="noreferrer" className="font-mono text-accent hover:underline">
                  {run.repo_name}
                  {run.pr_number ? `#${run.pr_number}` : ""} ↗
                </a>
              ) : (
                <span className="font-mono text-fg-soft">{run.repo_name}</span>
              )}
            </div>
          )}
        </div>

        <div className="flex shrink-0 flex-col items-start gap-1.5 lg:items-end">
          <span className="text-[11px] uppercase tracking-[0.12em] text-muted">Verdict</span>
          <VerdictBadge verdict={review.verdict} size="lg" />
        </div>
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3 border-t border-line pt-5 sm:grid-cols-4">
        {CATEGORIES.map((c) => (
          <div key={c} className="rounded-lg border border-line bg-raised/50 px-3 py-2.5">
            <div className={cx("text-xs", CATEGORY_STYLE[c])}>{CATEGORY_LABEL[c]}</div>
            <div className="mt-0.5 text-2xl font-semibold tabular-nums">{byCategory[c] ?? 0}</div>
          </div>
        ))}
      </div>
      {findings.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-3 text-xs text-muted">
          {SEVERITIES.filter((s) => bySeverity[s]).map((s) => (
            <span key={s} className="flex items-center gap-1.5">
              <span className={cx("size-2 rounded-full", SEVERITY_STYLE[s].dot)} />
              {bySeverity[s]} {SEVERITY_LABEL[s].toLowerCase()}
            </span>
          ))}
        </div>
      )}
    </Card>
  );
}

// ------------------------------------------------------------- telemetry

function TelemetryStrip({ review, findings }: { review: ReviewDetail; findings: FindingRead[] }) {
  const t = review.telemetry;
  const g = review.grounding_stats;
  const bySource = countBy(findings, (f) => f.source);
  const totalTokens = t.input_tokens + t.output_tokens;
  const errors = Object.entries(t.errors ?? {});

  const drops: [string, string, number][] = [
    ["Ungrounded", "dropped_ungrounded_count", g.dropped_ungrounded_count],
    ["Deduped", "deduped_count", g.deduped_count],
    ["Low confidence", "dropped_low_confidence_count", g.dropped_low_confidence_count],
    ["Capped", "capped_count", g.capped_count],
  ];

  return (
    <Card className="overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-2.5">
        <h2 className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">Pipeline Telemetry &amp; Grounding</h2>
        <div className="flex gap-1.5 font-mono text-[11px]">
          <ModePill on={t.enable_static} label="static" />
          <ModePill on={g.grounding_enabled} label="grounding" />
        </div>
      </div>

      <div className="grid divide-line max-lg:divide-y lg:grid-cols-[1.1fr_1fr_1.6fr] lg:divide-x">
        <div className="grid grid-cols-3 gap-3 p-4">
          <Metric label="Latency" value={formatMs(t.latency_ms)} />
          <Metric
            label="Tokens"
            value={formatNumber(totalTokens)}
            sub={`${formatNumber(t.input_tokens)} in · ${formatNumber(t.output_tokens)} out`}
          />
          <Metric label="Model" value={t.model || "—"} mono small />
        </div>

        <div className="p-4">
          <div className="mb-2 text-[11px] text-muted">Final findings by source</div>
          <div className="flex gap-4">
            {SOURCES.map((s) => (
              <div key={s} className="flex items-baseline gap-1.5">
                <SourceBadge source={s} />
                <span className="text-lg font-semibold tabular-nums">{bySource[s] ?? 0}</span>
              </div>
            ))}
          </div>
          <SourceBar counts={bySource} />
          <div className="mt-2 text-[11px] text-faint">
            {t.files_reviewed} file{t.files_reviewed === 1 ? "" : "s"} reviewed
            {t.files_skipped ? ` · ${t.files_skipped} skipped` : ""}
            {t.passes.length > 0 && ` · ${t.passes.length} LLM pass${t.passes.length === 1 ? "" : "es"}`}
          </div>
        </div>

        <div className="p-4">
          <div className="mb-2 flex items-center justify-between text-[11px] text-muted">
            <span>Verifier funnel</span>
            <span className="font-mono text-faint">
              {g.raw_static_count} static + {g.raw_llm_count} llm → {g.final_count} final
            </span>
          </div>
          <div className="grid grid-cols-4 gap-2">
            {drops.map(([label, key, n]) => (
              <div
                key={key}
                title={key}
                className={cx(
                  "rounded-md border px-2.5 py-2",
                  n > 0 ? "border-amber-500/30 bg-amber-500/[0.07]" : "border-line bg-raised/40",
                )}
              >
                <div className={cx("text-lg font-semibold tabular-nums", n > 0 ? "text-amber-200" : "text-fg-soft")}>
                  −{n}
                </div>
                <div className="truncate text-[11px] text-muted">{label}</div>
              </div>
            ))}
          </div>
          {!g.grounding_enabled && (
            <p className="mt-2 text-[11px] text-amber-300/90">
              Grounding disabled — raw findings are shown unfiltered.
            </p>
          )}
        </div>
      </div>

      {errors.length > 0 && (
        <div className="border-t border-line bg-red-500/[0.06] px-4 py-2.5 text-xs">
          <span className="font-medium text-red-300">Pipeline warnings:</span>
          <ul className="mt-1 space-y-0.5 font-mono text-red-200/80">
            {errors.map(([stage, msg]) => (
              <li key={stage}>
                <span className="text-red-300">{stage}</span>: {msg}
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}

function ModePill({ on, label }: { on: boolean; label: string }) {
  return (
    <span
      className={cx(
        "rounded-full border px-2 py-0.5",
        on ? "border-emerald-500/40 text-emerald-300" : "border-line-strong text-faint line-through",
      )}
    >
      {label} {on ? "on" : "off"}
    </span>
  );
}

function Metric({ label, value, sub, mono, small }: { label: string; value: string; sub?: string; mono?: boolean; small?: boolean }) {
  return (
    <div className="min-w-0">
      <div className="text-[11px] text-muted">{label}</div>
      <div
        className={cx("mt-0.5 truncate font-semibold tabular-nums", small ? "text-sm leading-7" : "text-lg", mono && "font-mono")}
        title={value}
      >
        {value}
      </div>
      {sub && <div className="truncate text-[11px] text-faint">{sub}</div>}
    </div>
  );
}

export function SourceBar({ counts }: { counts: Partial<Record<Source, number>> }) {
  const total = SOURCES.reduce((n, s) => n + (counts[s] ?? 0), 0);
  return (
    <div className="mt-3 flex h-1.5 w-full overflow-hidden rounded-full bg-line">
      {total > 0 &&
        SOURCES.map((s) =>
          counts[s] ? (
            <div
              key={s}
              className={SOURCE_BAR[s]}
              style={{ width: `${((counts[s] ?? 0) / total) * 100}%` }}
              title={`${SOURCE_LABEL[s]}: ${counts[s]}`}
            />
          ) : null,
        )}
    </div>
  );
}

// ---------------------------------------------------------------- filters

function FilterBar({
  findings,
  filters,
  setFilters,
}: {
  findings: FindingRead[];
  filters: Filters;
  setFilters: (f: Filters) => void;
}) {
  const sev = countBy(findings, (f) => f.severity);
  const cat = countBy(findings, (f) => f.category);
  const src = countBy(findings, (f) => f.source);

  function toggle<K extends keyof Filters>(group: K, value: Filters[K] extends Set<infer V> ? V : never) {
    const next = new Set(filters[group] as Set<typeof value>);
    if (next.has(value)) next.delete(value);
    else next.add(value);
    setFilters({ ...filters, [group]: next });
  }

  const any = filters.severity.size + filters.category.size + filters.source.size > 0;

  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-line bg-surface px-4 py-2.5">
      <ChipGroup label="Severity">
        {SEVERITIES.map((s) => (
          <Chip key={s} active={filters.severity.has(s)} count={sev[s] ?? 0} onClick={() => toggle("severity", s)}>
            <span className={cx("size-1.5 rounded-full", SEVERITY_STYLE[s].dot)} />
            {SEVERITY_LABEL[s]}
          </Chip>
        ))}
      </ChipGroup>
      <ChipGroup label="Category">
        {CATEGORIES.map((c) => (
          <Chip key={c} active={filters.category.has(c)} count={cat[c] ?? 0} onClick={() => toggle("category", c)}>
            {CATEGORY_LABEL[c]}
          </Chip>
        ))}
      </ChipGroup>
      <ChipGroup label="Source">
        {SOURCES.map((s) => (
          <Chip key={s} active={filters.source.has(s)} count={src[s] ?? 0} onClick={() => toggle("source", s)}>
            <span className="font-mono">{s}</span>
          </Chip>
        ))}
      </ChipGroup>
      {any && (
        <button
          type="button"
          onClick={() => setFilters(emptyFilters())}
          className="ml-auto text-xs text-muted hover:text-fg"
        >
          Clear filters
        </button>
      )}
    </div>
  );
}

function ChipGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="mr-1 text-[11px] font-medium uppercase tracking-wider text-faint">{label}</span>
      {children}
    </div>
  );
}

function Chip({
  active,
  count,
  onClick,
  children,
}: {
  active: boolean;
  count: number;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      disabled={count === 0 && !active}
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors disabled:cursor-default disabled:opacity-35",
        active
          ? "border-accent/70 bg-accent-soft text-fg"
          : "border-line bg-raised/40 text-fg-soft hover:border-line-strong enabled:hover:text-fg",
      )}
    >
      {children}
      <span className={cx("font-mono tabular-nums", active ? "text-accent" : "text-faint")}>{count}</span>
    </button>
  );
}

function GitHubIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" className="text-muted" aria-hidden="true">
      <path d="M8 0c4.42 0 8 3.58 8 8a8.01 8.01 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z" />
    </svg>
  );
}
