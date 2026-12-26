"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cx } from "@/lib/format";

const LINKS = [
  { href: "/", label: "Analyzer", match: (p: string) => p === "/" },
  {
    href: "/history",
    label: "History & Stats",
    match: (p: string) => p.startsWith("/history") || p.startsWith("/reviews"),
  },
] as const;

function Links({ pathname }: { pathname: string | null }) {
  return (
    <div className="flex items-center gap-1 text-sm">
      {LINKS.map((l) => {
        const active = pathname !== null && l.match(pathname);
        return (
          <Link
            key={l.href}
            href={l.href}
            aria-current={active ? "page" : undefined}
            className={cx(
              "rounded-md px-3 py-1.5 transition-colors",
              active ? "bg-raised text-fg" : "text-muted hover:bg-raised/60 hover:text-fg",
            )}
          >
            {l.label}
          </Link>
        );
      })}
    </div>
  );
}

function LiveLinks() {
  return <Links pathname={usePathname()} />;
}

/** Pass `pathname={null}` for the static (Suspense fallback) rendering. */
export function NavLinks({ pathname }: { pathname?: string | null }) {
  return pathname === undefined ? <LiveLinks /> : <Links pathname={pathname} />;
}
