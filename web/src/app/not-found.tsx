/*
 * app/not-found.tsx — the P25 designed 404 (roadmap P25; plan item 8).
 *
 * Next's static export emits `out/404.html` from this root not-found.tsx,
 * and Vercel serves it for any unknown path. It deliberately does NOT
 * load the artifact: a missing/invalid artifact must fail `next build`
 * (decision Q3), never be masked by this page. The one error a real
 * visitor can still hit is a dead `/match/<id>/` link — every weekly
 * refresh drops completed fixtures, so every shared link eventually 404s
 * — and this page gives that a designed explanation.
 */

import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";

export const metadata: Metadata = {
  title: "Match not found — VCT Predictor",
};

/**
 * Renders the designed 404 page for unknown paths.
 *
 * @returns The `<main>` shell with the heading, one explanatory sentence
 *   and a link back to the fixture list.
 * @throws Nothing — this page loads no data and cannot fail the build.
 */
export default function NotFound(): JSX.Element {
  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-6 p-8 font-sans">
      <h1 className="text-2xl font-semibold">Match not found</h1>
      <p className="text-sm text-muted">
        Predictions cover upcoming fixtures only, so a match drops off
        after it is played or rescheduled.
      </p>
      <Link href="/" className="text-sm text-muted hover:underline">
        See upcoming fixtures
      </Link>
    </main>
  );
}
