/*
 * app/not-found.tsx — the P25 designed 404, refreshed for the site
 * navigation (roadmap P25, P41b; plan item 9).
 *
 * Next's static export emits `out/404.html` from this root not-found.tsx,
 * and Vercel serves it for any unknown path. It deliberately does NOT
 * load the artifact: a missing/invalid artifact must fail `next build`
 * (decision Q3), never be masked by this page. The one error a real
 * visitor can still hit is a dead `/match/<id>/` or `/events/<key>/` link
 * — every refresh drops old records, so shared links eventually 404 — and
 * this page gives that a designed explanation inside the shared header
 * (with no tab marked current).
 */

import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";

import { PageShell } from "@/components/site";
import { EVENTS_HREF, HOME_HREF } from "@/routes";

export const metadata: Metadata = {
  title: "Page not found — VCT Predictor",
};

/**
 * Renders the designed 404 page for unknown paths.
 *
 * @returns A `PageShell` with no active tab and no artifact notices, the
 *   heading, one explanatory paragraph and links to home and the Events
 *   index.
 * @throws Nothing — this page loads no data and cannot fail the build.
 */
export default function NotFound(): JSX.Element {
  return (
    <PageShell active={null}>
      <h1 className="text-2xl font-semibold">Page not found</h1>
      <p className="text-sm text-muted">
        This page is not part of the current fixtures, events or results.
        Matches and events leave the site as the schedule moves on.
      </p>
      <p className="flex flex-wrap gap-x-4 text-sm">
        <Link href={HOME_HREF} className="text-muted hover:underline">
          See upcoming fixtures
        </Link>
        <Link href={EVENTS_HREF} className="text-muted hover:underline">
          Browse events
        </Link>
      </p>
    </PageShell>
  );
}
