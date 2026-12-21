/*
 * SiteNav.tsx — the site's primary tab bar (task 130 / P41b, decision D3).
 *
 * A pure server component with no client JS: the active tab is passed
 * explicitly by `PageShell` rather than derived from the pathname, because
 * the active tab on event and match pages depends on data (an event's
 * status) that a pathname cannot tell. Tabs use `aria-current="page"` for
 * the four top-level pages and `aria-current="true"` for sub-pages (event
 * and match detail pages), with identical active styling.
 *
 * The list wraps with `flex-wrap` on narrow screens and never uses
 * `overflow-x-auto`, which would clip the global `:focus-visible` outline.
 */

import Link from "next/link";
import type { JSX } from "react";

import {
  EVENTS_HREF,
  HOME_HREF,
  METHODOLOGY_HREF,
  PAST_EVENTS_HREF,
} from "@/routes";

/** Top-level navigation tabs (null means no tab is marked current). */
export type NavTab = "home" | "events" | "past" | "methodology" | null;

/** Which `aria-current` value to emit for the active tab. */
export type NavCurrentIs = "page" | "section";

/** One tab definition rendered by `SiteNav`. */
interface NavItem {
  /** Stable React key and tab identifier. */
  tab: Exclude<NavTab, null>;
  /** Visible tab label. */
  label: string;
  /** Absolute route href. */
  href: string;
}

/** The four top-level tabs in display order. */
const NAV_ITEMS: readonly NavItem[] = [
  { tab: "home", label: "Home", href: HOME_HREF },
  { tab: "events", label: "Events", href: EVENTS_HREF },
  { tab: "past", label: "Past events", href: PAST_EVENTS_HREF },
  { tab: "methodology", label: "Methodology", href: METHODOLOGY_HREF },
];

/** Props of the primary navigation bar (see component doc). */
export interface SiteNavProps {
  /** Which tab is marked current, or `null` for none. */
  active: NavTab;
  /**
   * `aria-current` value used when `active` is non-null: `"page"` for the
   * four top-level pages (default), `"section"` for sub-pages such as
   * `/events/<key>/` and `/match/<id>/` (rendered as `"true"`).
   */
  currentIs?: NavCurrentIs;
}

/**
 * Renders the primary `nav[aria-label="Main"]` tab bar.
 *
 * @param props.active - The tab to mark current, or `null` for none.
 * @param props.currentIs - `"page"` (default) or `"section"`; controls the
 *   `aria-current` value on the active link.
 * @returns A `<nav aria-label="Main">` containing a wrapping `<ul>` of the
 *   four tab links. The active link carries `aria-current="page"` or
 *   `aria-current="true"` and the active underline styling; inactive links
 *   are muted with a transparent underline.
 * @throws Nothing — pure rendering of fixed data.
 */
export function SiteNav({
  active,
  currentIs = "page",
}: SiteNavProps): JSX.Element {
  const ariaCurrent = currentIs === "section" ? "true" : "page";
  return (
    <nav aria-label="Main">
      <ul className="flex flex-wrap items-center gap-x-1">
        {NAV_ITEMS.map((item) => {
          const isActive = item.tab === active;
          const tabClass =
            "inline-block border-b-2 px-3 py-2 text-sm " +
            (isActive
              ? "border-accent font-semibold"
              : "border-transparent text-muted hover:text-[inherit]");
          return (
            <li key={item.tab}>
              <Link
                href={item.href}
                aria-current={isActive ? ariaCurrent : undefined}
                className={tabClass}
              >
                {item.label}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
