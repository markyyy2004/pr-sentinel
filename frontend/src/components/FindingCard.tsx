"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { findingAnchorId } from "@/lib/diff";
import { cx } from "@/lib/format";
import type { FeedbackRead, FeedbackVerdict, FindingRead } from "@/lib/types";
import { CategoryBadge, ConfidenceBadge, SEVERITY_STYLE, SeverityBadge, SourceBadge, Spinner } from "./ui";

interface Props {
  finding: FindingRead;
  onFeedback?: (findingId: number, feedback: FeedbackRead) => void;
  /** Show `file:line` in the header (for cards rendered outside the diff). */
  showLocation?: boolean;
}

export function FindingCard({ finding, onFeedback, showLocation }: Props) {
  const lines =
    finding.line_start === finding.line_end ? `L${finding.line_start}` : `L${finding.line_start}–L${finding.line_end}`;
  return (
    <article
      id={findingAnchorId(finding.id)}
      className="scroll-mt-24 overflow-hidden rounded-lg border border-line-strong bg-raised font-sans shadow-[0_4px_24px_-8px_rgba(0,0,0,0.6)]"
    >
      <div className={cx("h-0.5 w-full", SEVERITY_STYLE[finding.severity].dot)} />
      <div className="space-y-3 p-4">
        <header className="flex flex-wrap items-center gap-1.5">
          <SeverityBadge severity={finding.severity} />
          <CategoryBadge category={finding.category} />
          <SourceBadge source={finding.source} />
          <ConfidenceBadge confidence={finding.confidence} />
          <span className="ml-auto font-mono text-[11px] text-faint">
            {showLocation ? `${finding.file_path}:` : ""}
            {lines}
          </span>
        </header>

        <div>
          <h3 className="text-[15px] font-semibold leading-snug text-fg">{finding.title}</h3>
          <p className="mt-1.5 whitespace-pre-line text-sm leading-relaxed text-fg-soft">{finding.explanation}</p>
        </div>

        {finding.suggested_fix.trim() && <SuggestedFix code={finding.suggested_fix} />}

        <FeedbackButtons finding={finding} onFeedback={onFeedback} />
      </div>
    </article>
  );
}

function SuggestedFix({ code }: { code: string }) {
  const [copied, setCopied] = useState<"ok" | "fail" | null>(null);

  async function copy() {
    let ok = false;
    try {
      await navigator.clipboard.writeText(code);
      ok = true;
    } catch {
      // Fallback for non-secure contexts (e.g. LAN IP over http).
      const ta = document.createElement("textarea");
      ta.value = code;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      ok = document.execCommand("copy");
      ta.remove();
    }
    setCopied(ok ? "ok" : "fail");
    setTimeout(() => setCopied(null), 1600);
  }

  return (
    <div className="overflow-hidden rounded-md border border-line bg-canvas">
      <div className="flex items-center justify-between border-b border-line px-3 py-1.5">
        <span className="text-[11px] font-medium uppercase tracking-wider text-muted">Suggested fix</span>
        <button
          type="button"
          onClick={copy}
          className={cx(
            "inline-flex items-center gap-1.5 rounded px-2 py-0.5 text-xs transition-colors",
            copied === "ok" ? "text-emerald-300" : copied === "fail" ? "text-red-300" : "text-muted hover:bg-raised hover:text-fg",
          )}
        >
          {copied === "ok" ? <CheckIcon /> : <CopyIcon />}
          {copied === "ok" ? "Copied" : copied === "fail" ? "Copy failed" : "Copy fix"}
        </button>
      </div>
      <pre className="max-h-80 overflow-auto px-3 py-2.5 font-mono text-[12.5px] leading-relaxed text-fg-soft">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function FeedbackButtons({
  finding,
  onFeedback,
}: {
  finding: FindingRead;
  onFeedback?: (findingId: number, feedback: FeedbackRead) => void;
}) {
  const [verdict, setVerdict] = useState<FeedbackVerdict | null>(finding.feedback?.verdict ?? null);
  const [pending, setPending] = useState<FeedbackVerdict | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function send(next: FeedbackVerdict) {
    if (pending || next === verdict) return;
    const previous = verdict;
    setVerdict(next); // optimistic
    setPending(next);
    setError(null);
    try {
      const saved = await api.submitFeedback(finding.id, { verdict: next, note: finding.feedback?.note ?? null });
      setVerdict(saved.verdict);
      onFeedback?.(finding.id, saved);
    } catch (err) {
      setVerdict(previous);
      setError(err instanceof Error ? err.message : "Could not save feedback");
    } finally {
      setPending(null);
    }
  }

  const btn = "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors disabled:cursor-wait";
  return (
    <footer className="flex flex-wrap items-center gap-2 border-t border-line pt-3">
      <span className="mr-1 text-xs text-faint">Was this useful?</span>
      <button
        type="button"
        onClick={() => send("helpful")}
        disabled={pending !== null}
        aria-pressed={verdict === "helpful"}
        className={cx(
          btn,
          verdict === "helpful"
            ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
            : "border-line text-muted hover:border-line-strong hover:text-fg",
        )}
      >
        {pending === "helpful" ? <Spinner className="size-3" /> : <ThumbIcon />}
        Helpful
      </button>
      <button
        type="button"
        onClick={() => send("false_positive")}
        disabled={pending !== null}
        aria-pressed={verdict === "false_positive"}
        className={cx(
          btn,
          verdict === "false_positive"
            ? "border-red-500/50 bg-red-500/15 text-red-300"
            : "border-line text-muted hover:border-line-strong hover:text-fg",
        )}
      >
        {pending === "false_positive" ? <Spinner className="size-3" /> : <ThumbIcon down />}
        False Positive
      </button>
      {verdict && !pending && !error && <span className="text-[11px] text-faint">Saved</span>}
      {error && <span className="text-[11px] text-red-300">{error}</span>}
    </footer>
  );
}

function CopyIcon() {
  return (
    <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
      <path d="M0 6.75C0 5.78.78 5 1.75 5h1.5a.75.75 0 0 1 0 1.5h-1.5a.25.25 0 0 0-.25.25v7.5c0 .14.11.25.25.25h7.5a.25.25 0 0 0 .25-.25v-1.5a.75.75 0 0 1 1.5 0v1.5A1.75 1.75 0 0 1 9.25 16h-7.5A1.75 1.75 0 0 1 0 14.25Z" />
      <path d="M5 1.75C5 .78 5.78 0 6.75 0h7.5C15.22 0 16 .78 16 1.75v7.5A1.75 1.75 0 0 1 14.25 11h-7.5A1.75 1.75 0 0 1 5 9.25Zm1.75-.25a.25.25 0 0 0-.25.25v7.5c0 .14.11.25.25.25h7.5a.25.25 0 0 0 .25-.25v-7.5a.25.25 0 0 0-.25-.25Z" />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
      <path d="M13.78 4.22a.75.75 0 0 1 0 1.06l-7.25 7.25a.75.75 0 0 1-1.06 0L2.22 9.28a.75.75 0 0 1 1.06-1.06L6 10.94l6.72-6.72a.75.75 0 0 1 1.06 0Z" />
    </svg>
  );
}

function ThumbIcon({ down }: { down?: boolean }) {
  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={down ? "rotate-180" : undefined}
    >
      <path d="M7 10v12M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
    </svg>
  );
}
