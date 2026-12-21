/*
 * PageShell.tsx — the shared page frame: skip link, site header with the
 * wordmark and tab bar, and the `<main>` container (task 130 / P41b,
 * decision D3).
 *
 * Each page renders `PageShell` itself rather than the root layout doing it,
 * so the active tab can be chosen explicitly per page from data (an event's
 * status) and page tests can assert `aria-current` directly without any
 * client JS. `ArtifactStateNotices` stays the first child of `<main>` when
 * `generatedAt` is supplied (P16 contract); the 404 omits it and loads no
 * artifact.
 *
 * Responsive layout: below `sm`, the wordmark sits on its own row above the
 * wrapping tab list; from `sm` up they sit on one row. No `overflow-x-auto`
 * is used, so the global `:focus-visible` outline is never clipped.
 */

import Link from "next/link";
import type { JSX, ReactNode } from "react";

import { ArtifactStateNotices } from "@/components/artifact-state";
import { HOME_HREF } from "@/routes";

import { SiteNav, type NavCurrentIs, type NavTab } from "./SiteNav";

/** Props of the shared page shell (see component doc). */
export interface PageShellProps {
  /** Which top-level tab is marked current, or `null` for none. */
  active: NavTab;
  /**
   * `aria-current` form for the active tab: `"page"` (default) for the four
   * top-level pages, `"section"` for detail pages.
   */
  currentIs?: NavCurrentIs;
  /**
   * The artifact's `generated_at` for the shared notices. When omitted (the
   * 404 page) no notices render and no artifact is loaded.
   */
  generatedAt?: string;
  /** The page's content, rendered inside `<main id="main">`. */
  children: ReactNode;
}

/**
 * Renders the skip link, banner header (wordmark + `SiteNav`) and the
 * `<main>` container with optional artifact-state notices.
 *
 * @param props.active - The tab to mark current, or `null` for none.
 * @param props.currentIs - `aria-current` form (`"page"` default,
 *   `"section"` for detail pages).
 * @param props.generatedAt - When given, `ArtifactStateNotices` renders as
 *   the first child of `<main>`; when omitted, no notices render.
 * @param props.children - The page body.
 * @returns A fragment with the skip link, `<header>` (wordmark link and
 *   `nav[aria-label="Main"]`) and `<main id="main">`.
 * @throws Nothing — composition only.
 */
export function PageShell({
  active,
  currentIs = "page",
  generatedAt,
  children,
}: PageShellProps): JSX.Element {
  return (
    <>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:border focus:border-border focus:bg-surface focus:px-3 focus:py-2 focus:text-sm"
      >
        Skip to content
      </a>
      <header className="border-b border-border">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:justify-between sm:gap-6 sm:px-8">
          <Link href={HOME_HREF} className="font-semibold">
            VCT Predictor
          </Link>
          <SiteNav active={active} currentIs={currentIs} />
        </div>
      </header>
      <main
        id="main"
        className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-6 px-4 py-6 font-sans sm:p-8"
      >
        {generatedAt !== undefined ? (
          <ArtifactStateNotices generatedAt={generatedAt} />
        ) : null}
        {children}
      </main>
    </>
  );
}
