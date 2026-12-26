"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, type ReactNode } from "react";
import { api } from "@/lib/api";
import { useLoad } from "@/lib/useLoad";
import {
  CATEGORY_LABEL,
  SEVERITY_LABEL,
  SOURCE_LABEL,
  cx,
  formatDate,
  formatMs,
  formatNumber,
  formatPercent,
  formatRelative,
} from "@/lib/format";
import { CATEGORIES, SEVERITIES, SOURCES, type ReviewList, type StatsResponse } from "@/lib/types";
import { SourceBar } from "./ReviewView";
import {
  CATEGORY_STYLE,
  Card,
  ErrorBanner,
  SEVERITY_STYLE,
  SOURCE_BAR,
  SectionTitle,
  Skeleton,
  VerdictBadge,
} from "./ui";

const PAGE_SIZE = 20;

export function HistoryDashboard() {
  const params = useSearchParams();
  const router = useRouter();
  const page = Math.max(1, Number.parseInt(params.get("page") ?? "1", 10) || 1);

  const stats = useLoad((signal) => api.getStats(signal), []);
  const reviews = useLoad((signal) => api.listReviews(page, PAGE_SIZE, signal), [page]);

  // An out-of-range page (e.g. after deletions) snaps back to the last page.
  const list = reviews.data;
  const lastPage = list ? Math.max(1, Math.ceil(list.total / list.page_size)) : 1;
  useEffect(() => {
    if (list && page > lastPage) router.replace(lastPage === 1 ? "/history" : `/history?page=${lastPage}`);
  }, [list, page, lastPage, router]);

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">History &amp; Quality</h1>
          <p className="mt-1.5 text-sm text-muted">Every review run, plus how reviewers rated the findings.</p>
        </div>
        <Link
          href="/"
          className="rounded-md bg-accent px-3.5 py-2 text-sm font-semibold text-white hover:brightness-110"
        >
          New review
        </Link>
      </div>

      <section>
        <SectionTitle>Quality</SectionTitle>
        {stats.error ? (
          <ErrorBanner error={stats.error} onRetry={stats.retry} />
        ) : !stats.data ? (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {Array.from({ length: 5 }, (_, i) => (
              <Skeleton key={i} className="h-28" />
            ))}
          </div>
        ) : (
          <Kpis stats={stats.data} />
        )}
      </section>

      <section>
        <SectionTitle
          aside={list && <span className="font-mono text-xs text-faint">{formatNumber(list.total)} runs</span>}
        >
          Review runs
        </SectionTitle>
        {reviews.error ? (
          <ErrorBanner error={reviews.error} onRetry={reviews.retry} />
        ) : (
          <ReviewsTable list={list} loading={reviews.loading} page={page} lastPage={lastPage} />
        )}
      </section>
    </div>
  );
}

function Kpis({ stats }: { stats: StatsResponse }) {
  const fb = stats.feedback;
  const sourceTotal = SOURCES.reduce((n, s) => n + (stats.findings_by_source[s] ?? 0), 0);
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
      <Kpi label="Total reviews" value={formatNumber(stats.total_reviews)}>
        <div className="flex gap-2.5 text-[11px] text-muted">
          <span className="text-red-300">{stats.verdicts.REQUEST_CHANGES ?? 0} changes</span>
          <span className="text-amber-300">{stats.verdicts.COMMENT ?? 0} comment</span>
          <span className="text-emerald-300">{stats.verdicts.APPROVE ?? 0} approve</span>
        </div>
      </Kpi>
      <Kpi label="Total findings" value={formatNumber(stats.total_findings)}>
        <div className="flex flex-wrap gap-x-2.5 text-[11px] text-muted">
          {SEVERITIES.filter((s) => stats.findings_by_severity[s]).map((s) => (
            <span key={s} className="flex items-center gap-1">
              <span className={cx("size-1.5 rounded-full", SEVERITY_STYLE[s].dot)} />
              {stats.findings_by_severity[s]} {SEVERITY_LABEL[s].toLowerCase()}
            </span>
          ))}
        </div>
      </Kpi>
      <Kpi label="Helpful rate" value={formatPercent(fb.helpful_rate, 1)} tone="good">
        <RateBar rate={fb.helpful_rate} className="bg-emerald-400" />
        <div className="mt-1.5 text-[11px] text-muted">
          {fb.helpful} of {fb.total} rated
        </div>
      </Kpi>
      <Kpi label="False positive rate" value={formatPercent(fb.false_positive_rate, 1)} tone="bad">
        <RateBar rate={fb.false_positive_rate} className="bg-red-400" />
        <div className="mt-1.5 text-[11px] text-muted">
          {fb.false_positive} of {fb.total} rated
        </div>
      </Kpi>
      <Kpi label="Static / LLM / Hybrid" value={SOURCES.map((s) => stats.findings_by_source[s] ?? 0).join(" / ")}>
        <SourceBar counts={stats.findings_by_source} />
        <div className="mt-1.5 flex gap-2.5 text-[11px] text-muted">
          {SOURCES.map((s) => (
            <span key={s} className="flex items-center gap-1">
              <span className={cx("size-1.5 rounded-full", SOURCE_BAR[s])} />
              {SOURCE_LABEL[s]} {sourceTotal ? formatPercent((stats.findings_by_source[s] ?? 0) / sourceTotal) : "—"}
            </span>
          ))}
        </div>
      </Kpi>
    </div>
  );
}

function Kpi({
  label,
  value,
  tone,
  children,
}: {
  label: string;
  value: string;
  tone?: "good" | "bad";
  children?: ReactNode;
}) {
  return (
    <Card className="flex flex-col justify-between gap-3 p-4">
      <div>
        <div className="text-xs text-muted">{label}</div>
        <div
          className={cx(
            "mt-1 text-2xl font-semibold tracking-tight tabular-nums",
            tone === "good" && value !== "—" && "text-emerald-200",
            tone === "bad" && value !== "—" && "text-red-200",
          )}
        >
          {value}
        </div>
      </div>
      <div>{children}</div>
    </Card>
  );
}

function RateBar({ rate, className }: { rate: number | null; className: string }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-line">
      {rate !== null && <div className={cx("h-full rounded-full", className)} style={{ width: `${rate * 100}%` }} />}
    </div>
  );
}

function ReviewsTable({
  list,
  loading,
  page,
  lastPage,
}: {
  list: ReviewList | null;
  loading: boolean;
  page: number;
  lastPage: number;
}) {
  if (!list && loading) return <Skeleton className="h-80 w-full" />;
  if (!list) return null;

  if (list.total === 0) {
    return (
      <Card className="px-6 py-14 text-center">
        <p className="text-sm text-fg-soft">No reviews yet.</p>
        <Link href="/" className="mt-2 inline-block text-sm text-accent hover:underline">
          Run your first review →
        </Link>
      </Card>
    );
  }

  return (
    <Card className={cx("overflow-hidden transition-opacity", loading && "opacity-60")}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[56rem] text-sm">
          <thead>
            <tr className="border-b border-line text-left text-[11px] uppercase tracking-wider text-faint">
              <th className="px-4 py-2.5 font-medium">Review</th>
              <th className="px-4 py-2.5 font-medium">Verdict</th>
              <th className="px-4 py-2.5 font-medium">Severity</th>
              <th className="px-4 py-2.5 font-medium">Categories</th>
              <th className="px-4 py-2.5 font-medium">Model</th>
              <th className="px-4 py-2.5 text-right font-medium">Latency</th>
              <th className="px-4 py-2.5 text-right font-medium">When</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line">
            {list.items.map((r) => {
              const href = `/reviews/${r.id}`;
              const title = r.title || (r.repo_name ? `${r.repo_name}#${r.pr_number ?? ""}` : `Review #${r.id}`);
              return (
                <tr key={r.id} className="group relative hover:bg-raised/60">
                  <td className="max-w-[22rem] px-4 py-3">
                    <Link href={href} className="block truncate font-medium text-fg after:absolute after:inset-0 group-hover:text-accent">
                      {title}
                    </Link>
                    <div className="mt-0.5 flex items-center gap-2 font-mono text-[11px] text-faint">
                      <span>#{r.id}</span>
                      {r.repo_name && r.title && (
                        <span className="truncate">
                          {r.repo_name}
                          {r.pr_number ? `#${r.pr_number}` : ""}
                        </span>
                      )}
                      <span>
                        · {r.finding_count} finding{r.finding_count === 1 ? "" : "s"}
                      </span>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <VerdictBadge verdict={r.verdict} />
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex gap-1">
                      {SEVERITIES.map((s) =>
                        r.severity_counts[s] ? (
                          <span
                            key={s}
                            title={SEVERITY_LABEL[s]}
                            className={cx("rounded border px-1.5 py-px font-mono text-[11px]", SEVERITY_STYLE[s].badge)}
                          >
                            {r.severity_counts[s]}
                            {s[0].toUpperCase()}
                          </span>
                        ) : null,
                      )}
                      {r.finding_count === 0 && <span className="text-xs text-faint">—</span>}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-xs">
                      {CATEGORIES.map((c) =>
                        r.category_counts[c] ? (
                          <span key={c} className={CATEGORY_STYLE[c]}>
                            {r.category_counts[c]} {CATEGORY_LABEL[c].toLowerCase()}
                          </span>
                        ) : null,
                      )}
                    </div>
                  </td>
                  <td className="max-w-[10rem] truncate px-4 py-3 font-mono text-xs text-muted" title={r.model}>
                    {r.model || "—"}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-xs tabular-nums text-muted">
                    {formatMs(r.latency_ms)}
                  </td>
                  <td className="px-4 py-3 text-right text-xs whitespace-nowrap text-muted" title={formatDate(r.created_at)}>
                    {formatRelative(r.created_at)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="flex items-center justify-between border-t border-line px-4 py-2.5 text-xs text-muted">
        <span>
          {(page - 1) * list.page_size + 1}–{Math.min(page * list.page_size, list.total)} of {formatNumber(list.total)}
        </span>
        <div className="flex items-center gap-1">
          <PageLink page={page - 1} disabled={page <= 1}>
            ← Prev
          </PageLink>
          <span className="px-2 font-mono tabular-nums">
            {page} / {lastPage}
          </span>
          <PageLink page={page + 1} disabled={page >= lastPage}>
            Next →
          </PageLink>
        </div>
      </div>
    </Card>
  );
}

function PageLink({ page, disabled, children }: { page: number; disabled: boolean; children: ReactNode }) {
  const cls = "rounded-md border border-line px-2.5 py-1";
  if (disabled) return <span className={cx(cls, "opacity-40")}>{children}</span>;
  return (
    <Link href={page === 1 ? "/history" : `/history?page=${page}`} className={cx(cls, "hover:border-line-strong hover:text-fg")}>
      {children}
    </Link>
  );
}
