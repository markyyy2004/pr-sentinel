import type { FindingRead, ParsedFile, ParsedHunk } from "./types";

export type RowKind = "add" | "del" | "ctx" | "meta";

export interface DiffRow {
  kind: RowKind;
  oldLine: number | null;
  newLine: number | null;
  content: string;
}

// Mirrors the renderer in backend/app/services/diff_parser.py::_parse_file:
//   added/context: f"L{n:<width}: {marker} {content}"
//   removed:       f"{'':>{width + 1}}: - {content}"
//   no-newline:    f"{'':>{width + 1}}  \\{content}"
const TARGET_RE = /^L(\d+)\s*: ([+ ]) ?([\s\S]*)$/;
const REMOVED_RE = /^ +: - ?([\s\S]*)$/;

/** Rebuild side-by-side line numbers for a hunk from its rendered `text`. */
export function hunkRows(hunk: ParsedHunk): DiffRow[] {
  const rows: DiffRow[] = [];
  let oldLine = hunk.source_start;
  let removedIdx = 0;

  if (!hunk.text) {
    // Fallback: only new-side lines are known.
    for (const [n, content] of Object.entries(hunk.target_lines)
      .map(([k, v]) => [Number(k), v] as const)
      .sort((a, b) => a[0] - b[0])) {
      const added = hunk.added_lines.includes(n);
      rows.push({ kind: added ? "add" : "ctx", oldLine: null, newLine: n, content });
    }
    return rows;
  }

  for (const line of hunk.text.split("\n")) {
    const target = TARGET_RE.exec(line);
    if (target) {
      const newLine = Number(target[1]);
      const isAdd = target[2] === "+";
      // Prefer the structured content (exact), fall back to the rendered text.
      const content = hunk.target_lines[String(newLine)] ?? target[3];
      if (isAdd) {
        rows.push({ kind: "add", oldLine: null, newLine, content });
      } else {
        rows.push({ kind: "ctx", oldLine, newLine, content });
        oldLine += 1;
      }
      continue;
    }
    const removed = REMOVED_RE.exec(line);
    if (removed) {
      const n = hunk.removed_lines[removedIdx] ?? oldLine;
      removedIdx += 1;
      rows.push({ kind: "del", oldLine: n, newLine: null, content: removed[1] });
      oldLine = n + 1;
      continue;
    }
    if (line.trim()) rows.push({ kind: "meta", oldLine: null, newLine: null, content: line.trim() });
  }
  return rows;
}

export function hunkHeader(hunk: ParsedHunk): string {
  const head = `@@ -${hunk.source_start},${hunk.source_length} +${hunk.target_start},${hunk.target_length} @@`;
  return hunk.section_header ? `${head} ${hunk.section_header}` : head;
}

/**
 * Pick the new-file line each finding is rendered under: its `line_end` when that line
 * is visible in the diff, else `line_start`, else any visible line in its range.
 * Findings that cannot be anchored (possible with grounding disabled) are returned
 * separately so they are never silently hidden.
 */
export function anchorFindings(
  file: ParsedFile,
  findings: FindingRead[],
): { byLine: Map<number, FindingRead[]>; unanchored: FindingRead[] } {
  const visible = new Set<number>();
  for (const h of file.hunks) for (const k of Object.keys(h.target_lines)) visible.add(Number(k));

  const byLine = new Map<number, FindingRead[]>();
  const unanchored: FindingRead[] = [];
  for (const f of findings) {
    let anchor: number | null = null;
    if (visible.has(f.line_end)) anchor = f.line_end;
    else if (visible.has(f.line_start)) anchor = f.line_start;
    else {
      for (let n = f.line_end; n >= f.line_start; n--) {
        if (visible.has(n)) {
          anchor = n;
          break;
        }
      }
    }
    if (anchor === null) unanchored.push(f);
    else byLine.set(anchor, [...(byLine.get(anchor) ?? []), f]);
  }
  return { byLine, unanchored };
}

export function findingAnchorId(id: number): string {
  return `finding-${id}`;
}
