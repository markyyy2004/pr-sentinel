"use client";

import { Fragment, useMemo } from "react";
import { anchorFindings, hunkHeader, hunkRows, type DiffRow } from "@/lib/diff";
import { cx } from "@/lib/format";
import type { FeedbackRead, FileStatus, FindingRead, ParsedFile } from "@/lib/types";
import { FindingCard } from "./FindingCard";
import { Chevron } from "./ui";

interface FileProps {
  file: ParsedFile;
  /** Findings for this file that pass the active filters. */
  findings: FindingRead[];
  /** Total findings on this file before filtering. */
  totalFindings: number;
  collapsed: boolean;
  onToggle: () => void;
  onFeedback: (findingId: number, feedback: FeedbackRead) => void;
}

const STATUS_STYLE: Record<FileStatus, string> = {
  added: "border-emerald-500/40 text-emerald-300",
  modified: "border-amber-500/35 text-amber-300",
  deleted: "border-red-500/40 text-red-300",
  renamed: "border-sky-500/40 text-sky-300",
};

export function DiffFile({ file, findings, totalFindings, collapsed, onToggle, onFeedback }: FileProps) {
  const hunks = useMemo(() => file.hunks.map((h) => ({ hunk: h, rows: hunkRows(h) })), [file.hunks]);
  const { byLine, unanchored } = useMemo(() => anchorFindings(file, findings), [file, findings]);

  // New-file lines covered by any (visible) finding, for the gutter highlight.
  const flagged = useMemo(() => {
    const s = new Set<number>();
    for (const f of findings) for (let n = f.line_start; n <= f.line_end && n - f.line_start < 500; n++) s.add(n);
    return s;
  }, [findings]);

  const stats = useMemo(() => {
    let add = 0;
    let del = 0;
    for (const { rows } of hunks)
      for (const r of rows) {
        if (r.kind === "add") add++;
        else if (r.kind === "del") del++;
      }
    return { add, del };
  }, [hunks]);

  return (
    <section id={fileAnchorId(file.file_path)} className="scroll-mt-20 overflow-hidden rounded-xl border border-line bg-surface">
      <header className="sticky top-14 z-10 flex items-center gap-3 border-b border-line bg-raised/95 px-3 py-2 backdrop-blur">
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={!collapsed}
          aria-label={collapsed ? "Expand file" : "Collapse file"}
          className="rounded p-1 text-muted hover:bg-overlay hover:text-fg"
        >
          <Chevron open={!collapsed} />
        </button>
        <span
          className={cx(
            "rounded border px-1.5 py-px font-mono text-[10px] uppercase tracking-wide",
            STATUS_STYLE[file.status],
          )}
        >
          {file.status}
        </span>
        <span className="min-w-0 truncate font-mono text-[13px] text-fg">
          {file.old_path && file.old_path !== file.file_path && (
            <span className="text-muted">{file.old_path} → </span>
          )}
          {file.file_path}
        </span>
        <span className="ml-auto flex shrink-0 items-center gap-3 font-mono text-xs">
          {totalFindings > 0 && (
            <span className="rounded-full bg-accent-soft px-2 py-0.5 text-accent">
              {findings.length === totalFindings ? totalFindings : `${findings.length}/${totalFindings}`} finding
              {totalFindings === 1 ? "" : "s"}
            </span>
          )}
          <span className="text-add-fg">+{stats.add}</span>
          <span className="text-del-fg">−{stats.del}</span>
        </span>
      </header>

      {!collapsed && (
        <div className="font-mono text-[12.5px] leading-[1.6]">
          {unanchored.length > 0 && (
            <div className="space-y-3 border-b border-line bg-amber-500/5 p-3">
              <p className="font-sans text-xs text-amber-300">
                {unanchored.length} finding{unanchored.length === 1 ? " points" : "s point"} at lines that are not part of
                this diff; the grounding verifier would have dropped {unanchored.length === 1 ? "it" : "them"}.
              </p>
              {unanchored.map((f) => (
                <FindingCard key={f.id} finding={f} onFeedback={onFeedback} showLocation />
              ))}
            </div>
          )}

          {hunks.length === 0 && (
            <p className="px-4 py-6 text-center font-sans text-sm text-muted">No textual changes in this file.</p>
          )}

          {hunks.map(({ hunk, rows }, hi) => (
            <Fragment key={hi}>
              <div className="flex border-y border-line/60 bg-accent/[0.06] text-muted first:border-t-0">
                <span className="w-[6.5rem] shrink-0 select-none" />
                <span className="truncate px-3 py-1 text-[12px]">{hunkHeader(hunk)}</span>
              </div>
              {rows.map((row, ri) => {
                const anchored = row.newLine !== null ? byLine.get(row.newLine) : undefined;
                return (
                  <Fragment key={ri}>
                    <Row row={row} flagged={row.newLine !== null && flagged.has(row.newLine)} />
                    {anchored && (
                      <div className="space-y-3 border-y border-line bg-canvas/60 py-3 pr-3 pl-3 sm:pl-[6.5rem]">
                        {anchored.map((f) => (
                          <FindingCard key={f.id} finding={f} onFeedback={onFeedback} />
                        ))}
                      </div>
                    )}
                  </Fragment>
                );
              })}
            </Fragment>
          ))}
        </div>
      )}
    </section>
  );
}

function Row({ row, flagged }: { row: DiffRow; flagged: boolean }) {
  if (row.kind === "meta") {
    return (
      <div className="flex text-faint">
        <span className="w-[6.5rem] shrink-0" />
        <span className="px-3 italic">{row.content}</span>
      </div>
    );
  }
  const bg = row.kind === "add" ? "bg-add-bg" : row.kind === "del" ? "bg-del-bg" : "";
  const gutter = row.kind === "add" ? "bg-add-gutter" : row.kind === "del" ? "bg-del-gutter" : "";
  const marker = row.kind === "add" ? "+" : row.kind === "del" ? "-" : " ";
  return (
    <div className={cx("group flex", bg)} data-new-line={row.newLine ?? undefined}>
      <span
        className={cx(
          "w-[3.25rem] shrink-0 border-l-2 px-2 text-right text-faint select-none tabular-nums",
          gutter,
          flagged ? "border-accent" : "border-transparent",
        )}
      >
        {row.oldLine ?? ""}
      </span>
      <span className={cx("w-[3.25rem] shrink-0 px-2 text-right text-faint select-none tabular-nums", gutter, flagged && "text-accent")}>
        {row.newLine ?? ""}
      </span>
      <span
        className={cx(
          "w-5 shrink-0 text-center select-none",
          row.kind === "add" ? "text-add-fg" : row.kind === "del" ? "text-del-fg" : "text-faint",
        )}
      >
        {marker}
      </span>
      <span className="min-w-0 flex-1 pr-4 break-all whitespace-pre-wrap text-fg-soft">{row.content || " "}</span>
    </div>
  );
}

export function fileAnchorId(path: string): string {
  return `file-${path.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
}
