import type { ReactNode } from "react";
import { ApiError } from "@/lib/api";
import {
  CATEGORY_LABEL,
  SEVERITY_LABEL,
  SOURCE_LABEL,
  VERDICT_LABEL,
  cx,
} from "@/lib/format";
import type { Category, Severity, Source, Verdict } from "@/lib/types";

// ------------------------------------------------------------------ tokens

export const SEVERITY_STYLE: Record<Severity, { badge: string; dot: string }> = {
  critical: { badge: "border-red-500/40 bg-red-500/15 text-red-300", dot: "bg-red-500" },
  high: { badge: "border-orange-500/40 bg-orange-500/15 text-orange-300", dot: "bg-orange-500" },
  medium: { badge: "border-amber-500/35 bg-amber-500/10 text-amber-300", dot: "bg-amber-400" },
  low: { badge: "border-sky-500/30 bg-sky-500/10 text-sky-300", dot: "bg-sky-400" },
};

export const CATEGORY_STYLE: Record<Category, string> = {
  bug: "text-rose-300",
  security: "text-fuchsia-300",
  missing_test: "text-cyan-300",
  maintainability: "text-slate-300",
};

export const SOURCE_STYLE: Record<Source, string> = {
  static: "border-teal-500/35 bg-teal-500/10 text-teal-300",
  llm: "border-violet-500/35 bg-violet-500/10 text-violet-300",
  hybrid: "border-indigo-400/40 bg-indigo-400/15 text-indigo-200",
};

export const SOURCE_BAR: Record<Source, string> = {
  static: "bg-teal-400",
  llm: "bg-violet-400",
  hybrid: "bg-indigo-300",
};

const VERDICT_STYLE: Record<Verdict, string> = {
  REQUEST_CHANGES: "border-red-500/45 bg-red-500/15 text-red-300",
  COMMENT: "border-amber-500/45 bg-amber-500/15 text-amber-300",
  APPROVE: "border-emerald-500/45 bg-emerald-500/15 text-emerald-300",
};

// ------------------------------------------------------------------ badges

const pill = "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium whitespace-nowrap";

export function VerdictBadge({ verdict, size = "sm" }: { verdict: Verdict; size?: "sm" | "lg" }) {
  return (
    <span
      className={cx(
        "inline-flex items-center gap-2 rounded-md border font-semibold tracking-wide whitespace-nowrap",
        size === "lg" ? "px-3 py-1.5 text-sm" : "px-2 py-0.5 text-[11px]",
        VERDICT_STYLE[verdict],
      )}
    >
      <VerdictIcon verdict={verdict} />
      {size === "lg" ? VERDICT_LABEL[verdict] : verdict}
    </span>
  );
}

function VerdictIcon({ verdict }: { verdict: Verdict }) {
  const common = { width: 12, height: 12, viewBox: "0 0 16 16", fill: "currentColor", "aria-hidden": true };
  if (verdict === "APPROVE")
    return (
      <svg {...common}>
        <path d="M13.78 4.22a.75.75 0 0 1 0 1.06l-7.25 7.25a.75.75 0 0 1-1.06 0L2.22 9.28a.75.75 0 0 1 1.06-1.06L6 10.94l6.72-6.72a.75.75 0 0 1 1.06 0Z" />
      </svg>
    );
  if (verdict === "COMMENT")
    return (
      <svg {...common}>
        <path d="M1 2.75C1 1.78 1.78 1 2.75 1h10.5c.97 0 1.75.78 1.75 1.75v7.5A1.75 1.75 0 0 1 13.25 12H9.06l-2.57 2.57A1.46 1.46 0 0 1 4 13.54V12H2.75A1.75 1.75 0 0 1 1 10.25Z" />
      </svg>
    );
  return (
    <svg {...common}>
      <path d="M2.34 13.66A8 8 0 1 0 13.66 2.34 8 8 0 0 0 2.34 13.66ZM4.5 7.25h7a.75.75 0 0 1 0 1.5h-7a.75.75 0 0 1 0-1.5Z" />
    </svg>
  );
}

export function SeverityBadge({ severity }: { severity: Severity }) {
  return (
    <span className={cx(pill, SEVERITY_STYLE[severity].badge)}>
      <span className={cx("size-1.5 rounded-full", SEVERITY_STYLE[severity].dot)} />
      {SEVERITY_LABEL[severity]}
    </span>
  );
}

export function CategoryBadge({ category }: { category: Category }) {
  return (
    <span className={cx(pill, "border-line-strong bg-raised", CATEGORY_STYLE[category])}>
      {CATEGORY_LABEL[category]}
    </span>
  );
}

export function SourceBadge({ source }: { source: Source }) {
  return <span className={cx(pill, "font-mono uppercase tracking-wide text-[10px]", SOURCE_STYLE[source])}>{SOURCE_LABEL[source]}</span>;
}

export function ConfidenceBadge({ confidence }: { confidence: number }) {
  const pct = Math.round(confidence * 100);
  return (
    <span className={cx(pill, "border-line-strong bg-raised font-mono text-fg-soft")} title="Model confidence">
      <span className="relative h-1.5 w-8 overflow-hidden rounded-full bg-line-strong">
        <span className="absolute inset-y-0 left-0 rounded-full bg-accent" style={{ width: `${pct}%` }} />
      </span>
      {pct}%
    </span>
  );
}

// ------------------------------------------------------------------ layout

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cx("rounded-xl border border-line bg-surface", className)}>{children}</section>;
}

export function SectionTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex items-center justify-between gap-4">
      <h2 className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">{children}</h2>
      {aside}
    </div>
  );
}

export function Spinner({ className }: { className?: string }) {
  return (
    <svg className={cx("size-4 animate-spin", className)} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="3" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

export function ErrorBanner({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const isApi = error instanceof ApiError;
  const label = isApi ? error.label : "Error";
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div role="alert" className="flex items-start gap-3 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm">
      <span className="mt-0.5 shrink-0 rounded border border-red-500/50 bg-red-500/20 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-red-200">
        {label}
      </span>
      <p className="min-w-0 flex-1 break-words text-red-100">{message}</p>
      {onRetry && (
        <button onClick={onRetry} className="shrink-0 text-xs font-medium text-red-200 underline-offset-2 hover:underline">
          Retry
        </button>
      )}
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-pulse rounded-md bg-raised", className)} />;
}

export function Chevron({ open, className }: { open: boolean; className?: string }) {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 16 16"
      fill="currentColor"
      aria-hidden="true"
      className={cx("transition-transform", open && "rotate-90", className)}
    >
      <path d="M6.22 3.22a.75.75 0 0 1 1.06 0l4.25 4.25a.75.75 0 0 1 0 1.06l-4.25 4.25a.75.75 0 0 1-1.06-1.06L9.94 8 6.22 4.28a.75.75 0 0 1 0-1.06Z" />
    </svg>
  );
}
