"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { api, API_URL } from "@/lib/api";
import { cx } from "@/lib/format";
import { SAMPLE_DIFFS } from "@/lib/samples";
import type { AnalyzeRequest } from "@/lib/types";
import { Card, Chevron, ErrorBanner, Spinner } from "./ui";

type Tab = "diff" | "pr";

const PR_URL_RE = /^https?:\/\/(www\.)?github\.com\/[^/\s]+\/[^/\s]+\/pull\/\d+\/?(\S*)?$/i;

export function Analyzer() {
  const router = useRouter();
  const [tab, setTab] = useState<Tab>("diff");
  const [rawDiff, setRawDiff] = useState("");
  const [title, setTitle] = useState("");
  const [prUrl, setPrUrl] = useState("");
  const [sampleId, setSampleId] = useState<string | null>(null);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [enableStatic, setEnableStatic] = useState(true);
  const [enableGrounding, setEnableGrounding] = useState(true);
  const [loading, setLoading] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<unknown>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!loading) return;
    const started = Date.now();
    const t = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 250);
    return () => clearInterval(t);
  }, [loading]);

  // Cancel an in-flight request if the page unmounts.
  useEffect(() => () => abortRef.current?.abort(), []);

  const input = tab === "diff" ? rawDiff.trim() : prUrl.trim();
  const prUrlLooksWrong = tab === "pr" && prUrl.trim() !== "" && !PR_URL_RE.test(prUrl.trim());
  const canSubmit = input.length > 0 && !loading;

  function loadSample(id: string) {
    const s = SAMPLE_DIFFS.find((x) => x.id === id);
    if (!s) return;
    setRawDiff(s.diff);
    setTitle(s.title);
    setSampleId(id);
    setError(null);
  }

  async function submit(e?: FormEvent) {
    e?.preventDefault();
    if (!canSubmit) return;
    const body: AnalyzeRequest = {
      enable_static: enableStatic,
      enable_grounding: enableGrounding,
      ...(tab === "diff" ? { raw_diff: rawDiff, title: title.trim() || null } : { pr_url: prUrl.trim() }),
    };
    const controller = new AbortController();
    abortRef.current = controller;
    setError(null);
    setElapsed(0);
    setLoading(true);
    try {
      const review = await api.analyze(body, controller.signal);
      router.push(`/reviews/${review.run.id}`);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setError(err);
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
      setLoading(false);
    }
  }

  function cancel() {
    abortRef.current?.abort();
    setLoading(false);
  }

  const mode = enableStatic && enableGrounding ? "Hybrid + Grounded" : !enableStatic && !enableGrounding ? "Raw LLM" : enableStatic ? "Hybrid, ungrounded" : "LLM + Grounded";

  return (
    <div className="mx-auto max-w-4xl">
      <div className="mb-8">
        <h1 className="text-2xl font-semibold tracking-tight">Analyze a pull request</h1>
        <p className="mt-1.5 text-sm text-muted">
          Static analysis and a multi-pass LLM reviewer, merged and grounded to the lines your diff actually changes.
        </p>
      </div>

      <Card>
        <div role="tablist" aria-label="Input type" className="flex border-b border-line px-2">
          {(
            [
              ["diff", "Analyze Raw Diff"],
              ["pr", "Analyze GitHub PR URL"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              role="tab"
              type="button"
              aria-selected={tab === id}
              onClick={() => {
                setTab(id);
                setError(null);
              }}
              className={cx(
                "-mb-px border-b-2 px-4 py-3 text-sm font-medium transition-colors",
                tab === id ? "border-accent text-fg" : "border-transparent text-muted hover:text-fg-soft",
              )}
            >
              {label}
            </button>
          ))}
        </div>

        <form onSubmit={submit} className="space-y-5 p-5">
          {tab === "diff" ? (
            <>
              <div>
                <div className="mb-2 flex items-baseline justify-between">
                  <span className="text-xs font-medium text-fg-soft">Try a sample</span>
                  <span className="text-[11px] text-faint">One click fills the diff below</span>
                </div>
                <div className="grid gap-2 sm:grid-cols-3">
                  {SAMPLE_DIFFS.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => loadSample(s.id)}
                      className={cx(
                        "rounded-lg border px-3 py-2.5 text-left transition-colors",
                        sampleId === s.id && rawDiff === s.diff
                          ? "border-accent/70 bg-accent-soft"
                          : "border-line bg-raised hover:border-line-strong hover:bg-overlay",
                      )}
                    >
                      <span className="block text-sm font-medium text-fg">{s.label}</span>
                      <span className="mt-0.5 block text-xs leading-snug text-muted">{s.blurb}</span>
                    </button>
                  ))}
                </div>
              </div>

              <label className="block">
                <span className="mb-1.5 block text-xs font-medium text-fg-soft">
                  PR title <span className="font-normal text-faint">(optional)</span>
                </span>
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  maxLength={500}
                  placeholder="e.g. Add user report export"
                  className="w-full rounded-md border border-line bg-canvas px-3 py-2 text-sm outline-none placeholder:text-faint focus:border-accent/70 focus:ring-2 focus:ring-accent/20"
                />
              </label>

              <label className="block">
                <span className="mb-1.5 flex items-baseline justify-between text-xs font-medium text-fg-soft">
                  Unified diff
                  <span className="font-normal text-faint">
                    {rawDiff ? `${rawDiff.split("\n").length} lines` : "git diff / git format-patch output"}
                  </span>
                </span>
                <textarea
                  value={rawDiff}
                  onChange={(e) => {
                    setRawDiff(e.target.value);
                    setSampleId(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
                  }}
                  spellCheck={false}
                  rows={16}
                  placeholder={"diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,3 +1,4 @@\n ..."}
                  className="w-full resize-y rounded-md border border-line bg-canvas px-3 py-2.5 font-mono text-[12.5px] leading-relaxed outline-none placeholder:text-faint focus:border-accent/70 focus:ring-2 focus:ring-accent/20"
                />
              </label>
            </>
          ) : (
            <label className="block">
              <span className="mb-1.5 block text-xs font-medium text-fg-soft">Pull request URL</span>
              <input
                value={prUrl}
                onChange={(e) => setPrUrl(e.target.value)}
                inputMode="url"
                placeholder="https://github.com/owner/repo/pull/123"
                className="w-full rounded-md border border-line bg-canvas px-3 py-2.5 font-mono text-sm outline-none placeholder:text-faint focus:border-accent/70 focus:ring-2 focus:ring-accent/20"
              />
              <span className={cx("mt-1.5 block text-xs", prUrlLooksWrong ? "text-amber-300" : "text-faint")}>
                {prUrlLooksWrong
                  ? "This doesn't look like a GitHub pull request URL; the API will reject it."
                  : "The backend fetches the diff and full Python sources from GitHub (private repos need GITHUB_TOKEN)."}
              </span>
            </label>
          )}

          {/* Pipeline controls */}
          <div className="rounded-lg border border-line bg-raised/40">
            <button
              type="button"
              onClick={() => setControlsOpen((o) => !o)}
              aria-expanded={controlsOpen}
              className="flex w-full items-center justify-between px-4 py-2.5 text-sm"
            >
              <span className="flex items-center gap-2 font-medium text-fg-soft">
                <Chevron open={controlsOpen} />
                Pipeline Controls
              </span>
              <span className="rounded-full border border-line-strong bg-canvas px-2 py-0.5 font-mono text-[11px] text-fg-soft">
                {mode}
              </span>
            </button>
            {controlsOpen && (
              <div className="grid gap-3 border-t border-line px-4 py-4 sm:grid-cols-2">
                <Toggle
                  checked={enableStatic}
                  onChange={setEnableStatic}
                  label="Static analysis"
                  hint="Run the static scanner and merge its findings with the LLM's (source = hybrid when both agree)."
                  code="enable_static"
                />
                <Toggle
                  checked={enableGrounding}
                  onChange={setEnableGrounding}
                  label="Grounding verifier"
                  hint="Drop findings outside the diff, dedupe ±2 lines, drop confidence < 0.65, cap at 8."
                  code="enable_grounding"
                />
              </div>
            )}
          </div>

          {error !== null && <ErrorBanner error={error} />}

          {loading && (
            <div className="overflow-hidden rounded-lg border border-line bg-raised/50">
              <div className="h-0.5 w-full overflow-hidden bg-line">
                <div className="progress-indeterminate h-full w-2/5 bg-accent" />
              </div>
              <div className="flex items-center justify-between px-4 py-3 text-sm">
                <span className="flex items-center gap-2.5 text-fg-soft">
                  <Spinner className="text-accent" />
                  {tab === "pr" ? "Fetching PR from GitHub and running review" : "Running review pipeline"}
                  <span className="text-faint">
                    · parse → {enableStatic ? "static + " : ""}LLM passes{enableGrounding ? " → grounding" : ""}
                  </span>
                </span>
                <span className="font-mono text-xs tabular-nums text-muted">{elapsed}s</span>
              </div>
            </div>
          )}

          <div className="flex items-center justify-between gap-4 pt-1">
            <span className="hidden text-xs text-faint sm:block">
              API: <span className="font-mono">{API_URL}</span>
              {tab === "diff" && <> · <kbd className="font-mono">Ctrl</kbd>+<kbd className="font-mono">Enter</kbd> to run</>}
            </span>
            <div className="flex items-center gap-2">
              {loading && (
                <button
                  type="button"
                  onClick={cancel}
                  className="rounded-md border border-line px-3 py-2 text-sm text-muted hover:border-line-strong hover:text-fg"
                >
                  Cancel
                </button>
              )}
              <button
                type="submit"
                disabled={!canSubmit}
                className="inline-flex items-center gap-2 rounded-md bg-accent px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {loading ? <Spinner /> : null}
                {loading ? "Analyzing…" : "Run review"}
              </button>
            </div>
          </div>
        </form>
      </Card>
    </div>
  );
}

function Toggle({
  checked,
  onChange,
  label,
  hint,
  code,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  hint: string;
  code: string;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={cx(
          "relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition-colors",
          checked ? "bg-accent" : "bg-line-strong",
        )}
      >
        <span
          className={cx(
            "absolute top-0.5 left-0.5 size-4 rounded-full bg-white shadow transition-transform",
            checked && "translate-x-4",
          )}
        />
      </button>
      <span>
        <span className="flex items-center gap-2 text-sm font-medium text-fg">
          {label} <code className="font-mono text-[11px] font-normal text-faint">{code}</code>
        </span>
        <span className="mt-0.5 block text-xs leading-snug text-muted">{hint}</span>
      </span>
    </label>
  );
}
