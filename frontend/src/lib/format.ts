import type { Category, Severity, Source, Verdict } from "./types";

export const CATEGORY_LABEL: Record<Category, string> = {
  bug: "Bug",
  security: "Security",
  missing_test: "Missing test",
  maintainability: "Maintainability",
};

export const SEVERITY_LABEL: Record<Severity, string> = {
  critical: "Critical",
  high: "High",
  medium: "Medium",
  low: "Low",
};

export const SOURCE_LABEL: Record<Source, string> = {
  static: "Static",
  llm: "LLM",
  hybrid: "Hybrid",
};

export const VERDICT_LABEL: Record<Verdict, string> = {
  REQUEST_CHANGES: "Request changes",
  COMMENT: "Comment",
  APPROVE: "Approve",
};

export const SEVERITY_RANK: Record<Severity, number> = { critical: 0, high: 1, medium: 2, low: 3 };

export function formatMs(ms: number): string {
  if (!ms) return "0 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export function formatNumber(n: number): string {
  return new Intl.NumberFormat("en-US").format(n);
}

export function formatPercent(rate: number | null | undefined, digits = 0): string {
  if (rate === null || rate === undefined) return "—";
  return `${(rate * 100).toFixed(digits)}%`;
}

/**
 * Format an ISO timestamp. With no `timeZone` this uses the runtime's local zone, so it is
 * NOT deterministic between server and browser: render it via `<Timestamp>`, which shows
 * `formatDateUTC` until the component has mounted.
 */
export function formatDate(iso: string, timeZone?: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZone,
  }).format(d);
}

/** Deterministic (UTC) rendering, identical on server and client: `Dec 26, 2026, 02:05 PM UTC`. */
export function formatDateUTC(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${formatDate(iso, "UTC")} UTC`;
}

export function formatRelative(iso: string, now = Date.now()): string {
  const diff = Math.round((now - new Date(iso).getTime()) / 1000);
  if (Number.isNaN(diff)) return "";
  if (diff < 45) return "just now";
  const units: [number, string][] = [
    [60, "minute"],
    [3600, "hour"],
    [86400, "day"],
    [604800, "week"],
  ];
  let unit = "minute";
  let value = diff / 60;
  for (const [secs, name] of units) {
    if (diff >= secs) {
      unit = name;
      value = diff / secs;
    }
  }
  const n = Math.round(value);
  if (unit === "week" && n > 8) return formatDate(iso);
  return `${n} ${unit}${n === 1 ? "" : "s"} ago`;
}

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}
