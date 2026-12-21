/*
 * app/page.tsx — the Home page (P41b, design decision D4).
 *
 * Lists `artifact.home.match_ids` in order under a heading chosen by
 * `home.mode`:
 *   - `window`: "This week" (or "Next N days") with its fixtures;
 *   - `next`: "Next fixtures", the first-to-last date range, the fixture
 *     list and a line saying nothing is scheduled in the next 7 days;
 *   - `empty`: "Upcoming fixtures" with a bordered empty-state section
 *     pointing at Events and Past events.
 *
 * The heading, sub-lines, fixture list and "All events" link live inside
 * `PageShell` (Home tab current) and the Results section is gone: results
 * live on Past events and event pages.
 *
 * `getArtifact()` is called from this Server Component's top-level render,
 * which `next build --output export` evaluates during static generation, so
 * boundary validation still happens at BUILD time. The call remains
 * DELIBERATELY uncaught — an uncaught ajv validation failure (or a
 * missing/corrupt bundled artifact) fails `next build` loudly with the
 * validator's path-and-message instead of shipping a page rendered from
 * half-valid data (decision Q3). `homeFixtures` likewise throws on a
 * dangling `home.match_ids` entry so a broken artifact fails the build.
 *
 * @returns The statically rendered Home page JSX.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()` so a bad artifact fails the
 *   static-export build (see `@/data/loadArtifact` for the full contract).
 * @throws Error — propagated from `homeFixtures` when `home.match_ids`
 *   names a fixture that is not in `artifact.fixtures`.
 */

import Link from "next/link";
import type { JSX } from "react";

import { DateRange } from "@/components/events";
import { FixtureList } from "@/components/fixtures";
import { PageShell } from "@/components/site";
import { getArtifact } from "@/data/loadArtifact";
import type { Artifact, HomeMode } from "@/data/loadArtifact";
import { homeFixtures } from "@/eventIndex";
import { EVENTS_HREF, PAST_EVENTS_HREF } from "@/routes";

/**
 * Chooses the Home `<h1>` from the contract's home mode.
 *
 * @param mode - `artifact.home.mode`.
 * @param windowDays - `artifact.home.window_days`.
 * @returns `"This week"` or `"Next N days"` for `window`, `"Next
 *   fixtures"` for `next`, and `"Upcoming fixtures"` for `empty`.
 * @throws Error — when `mode` is outside the contract vocabulary.
 */
function homeHeading(mode: HomeMode, windowDays: number): string {
  switch (mode) {
    case "window":
      return windowDays === 7 ? "This week" : `Next ${windowDays} days`;
    case "next":
      return "Next fixtures";
    case "empty":
      return "Upcoming fixtures";
    default: {
      const unexpected: never = mode;
      throw new Error(`Home: unexpected home mode ${String(unexpected)}`);
    }
  }
}

/** Props of the synchronous Home body (see `HomeBody`). */
export interface HomeBodyProps {
  /** The validated artifact to render from. */
  artifact: Artifact;
}

/**
 * Renders the synchronous Home body for a validated artifact.
 *
 * @param props.artifact - The validated artifact.
 * @returns A `PageShell` with the Home tab current, the mode-specific `<h1>`
 *   and sub-line(s), either the fixture list plus an "All events" link or
 *   the bordered empty-state section with Events and Past events links.
 * @throws Error — propagated from `homeFixtures` when `home.match_ids` has
 *   a dangling id, or from `homeHeading` for an unknown mode.
 */
export function HomeBody({ artifact }: HomeBodyProps): JSX.Element {
  const fixtures = homeFixtures(artifact);
  const { mode, window_days: windowDays } = artifact.home;
  const heading = homeHeading(mode, windowDays);
  const first = fixtures[0];
  const last = fixtures[fixtures.length - 1];

  return (
    <PageShell active="home" generatedAt={artifact.generated_at}>
      <h1 className="text-2xl font-semibold">{heading}</h1>
      {mode === "window" ? (
        <p className="text-sm text-muted">
          Fixtures in the next {windowDays} days.
        </p>
      ) : null}
      {mode === "next" ? (
        <>
          <p className="text-sm text-muted">
            <DateRange
              start={first?.scheduled_at ?? null}
              end={last?.scheduled_at ?? null}
            />
          </p>
          <p className="text-sm text-muted">
            Nothing is scheduled in the next {windowDays} days.
          </p>
        </>
      ) : null}
      {mode === "empty" ? (
        <section
          aria-labelledby="home-empty-heading"
          className="flex flex-col gap-2 border border-border bg-surface-raised p-6"
        >
          <h2 id="home-empty-heading" className="text-lg font-medium">
            No upcoming fixtures
          </h2>
          <p className="max-w-prose text-sm text-muted">
            No matches are scheduled right now. This is normal between
            competitive stages; new fixtures appear here once they are
            announced.
          </p>
          <p className="flex flex-wrap gap-x-4 text-sm">
            <Link href={EVENTS_HREF} className="hover:underline">
              Events
            </Link>
            <Link href={PAST_EVENTS_HREF} className="hover:underline">
              Past events
            </Link>
          </p>
        </section>
      ) : (
        <>
          {fixtures.length > 0 ? <FixtureList fixtures={fixtures} /> : null}
          <p className="text-sm">
            <Link href={EVENTS_HREF} className="hover:underline">
              All events
            </Link>
          </p>
        </>
      )}
    </PageShell>
  );
}

/**
 * Renders the Home page from the loaded artifact.
 *
 * @returns The `HomeBody` for the loaded artifact.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()` so a bad artifact fails the
 *   static-export build.
 * @throws Error — propagated from `homeFixtures` for a dangling
 *   `home.match_ids` entry.
 */
export default async function Home() {
  const artifact = await getArtifact();
  return <HomeBody artifact={artifact} />;
}
