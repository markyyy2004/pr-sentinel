import Link from "next/link";
import { Suspense } from "react";
import { NavLinks } from "./NavLinks";

export function NavBar() {
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-canvas/85 backdrop-blur">
      <nav className="mx-auto flex h-14 w-full max-w-7xl items-center gap-6 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight text-fg">
          <Logo />
          <span>PR Sentinel</span>
        </Link>
        {/* usePathname suspends on dynamic routes under cacheComponents; the fallback
            renders the same links without the active highlight. */}
        <Suspense fallback={<NavLinks pathname={null} />}>
          <NavLinks />
        </Suspense>
      </nav>
    </header>
  );
}

function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M12 2.5 4 5.5v6c0 4.7 3.3 8.7 8 10 4.7-1.3 8-5.3 8-10v-6l-8-3Z"
        className="fill-accent-soft stroke-accent"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="m8.5 12 2.5 2.5 4.5-5"
        className="stroke-accent"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
