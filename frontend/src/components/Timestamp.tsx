"use client";

import { useSyncExternalStore } from "react";
import { formatDate, formatDateUTC, formatRelative } from "@/lib/format";

const noopSubscribe = () => () => {};

/** `false` during SSR and hydration, `true` once mounted in the browser. */
function useMounted(): boolean {
  return useSyncExternalStore(
    noopSubscribe,
    () => true,
    () => false,
  );
}

/**
 * Hydration-safe timestamp. Server render and hydration show a deterministic UTC string;
 * after mount it switches to the viewer's local time zone (or a relative "3 hours ago").
 */
export function Timestamp({ iso, relative = false, className }: { iso: string; relative?: boolean; className?: string }) {
  const mounted = useMounted();
  const absolute = mounted ? formatDate(iso) : formatDateUTC(iso);
  const text = mounted && relative ? formatRelative(iso) : absolute;
  return (
    <time dateTime={iso} title={absolute} className={className} suppressHydrationWarning>
      {text}
    </time>
  );
}
