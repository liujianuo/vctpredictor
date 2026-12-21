/*
 * app/match/[matchId]/page.tsx — the P15b match detail route.
 *
 * Statically generates one page per artifact fixture (decision P15b) and,
 * from P34 on, one page per completed result as well: `generateStaticParams`
 * lists the fixture `match_id`s then the result `match_id`s, both in
 * artifact order, `dynamicParams = false` forbids any id not in that list,
 * and the page looks the id up in `fixtures` first and then in `results`,
 * calling `notFound()` when it is in neither (the off-season placeholder,
 * below).
 *
 * ## The page owns the heading hierarchy (decision 9)
 *
 * The page renders the `<h1>` ("{team_a} vs {team_b}") and passes
 * `headings` to `MatchDetailView`, which renders one `<h2>` per tier and
 * switches its `<section>`s from `aria-label` to `aria-labelledby`. The
 * panels stay neutral: they only change their label element via `labelAs`.
 *
 * ## Q3 build-time validation is preserved
 *
 * `getArtifact()` is called from the top-level Server Component render (and
 * again inside `generateStaticParams` / `generateMetadata`) and is
 * DELIBERATELY uncaught: a missing/schema-invalid artifact still fails
 * `next build` loudly. Each call re-reads the file — there is no cache, and
 * adding one is out of scope (decision 8). Likewise `MatchDetailView`'s
 * malformed-vector throw is not caught: a bad fixture must fail the build.
 *
 * ## P16 stale banner
 *
 * The page renders the shared `ArtifactStateNotices` as the FIRST child of
 * `<main>` (before the back link), so the client-side stale-artifact banner
 * appears on this screen exactly as it does on the fixture list. The
 * uncaught-throw contract above is unchanged by P16.
 *
 * ## Off-season placeholder (decision 7)
 *
 * Next 16's `output: "export"` rejects a dynamic route whose
 * `generateStaticParams` returns `[]`. Observed (task 075 BUILD, run
 * against `edge_off_season.json`):
 *
 * ```
 * Error: Page "/match/[matchId]" returned an empty array from
 * "generateStaticParams()". With "output: export", at least one route
 * must be generated.
 * ```
 *
 * When the artifact has neither fixtures nor results, `generateStaticParams`
 * therefore returns one placeholder param `{ matchId: PLACEHOLDER_MATCH_ID }`
 * instead of an empty list, and the page calls `notFound()` for that (and
 * any) id that is not in the artifact. The placeholder string is never a valid
 * `match_id` (real ids are numeric, so a leading underscore cannot
 * collide), and `notFound()` during prerender is tolerated by the static
 * export (verified in the task-075 BUILD note). No runtime fetch is
 * involved.
 */

import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import type { JSX } from "react";

import { DataBackingBadge, FixtureTimestamp } from "@/components/fixtures";
import { Bo5Caveat, MatchDetailView } from "@/components/match-detail";
import { ResultDetailView } from "@/components/results";
import { PageShell } from "@/components/site";
import { TeamMark } from "@/components/team";
import { getArtifact } from "@/data/loadArtifact";
import type {
  Artifact,
  CompletedFixture,
  Fixture,
} from "@/data/loadArtifact";
import { findEvent, navSectionForEvent } from "@/eventIndex";
import { METHODOLOGY_HREF, eventHref } from "@/routes";

/**
 * When `false`, an id missing from `generateStaticParams` resolves to a
 * 404 and is never rendered on demand — the static export ships exactly
 * the listed ids (plus the off-season placeholder, which `notFound()`s).
 */
export const dynamicParams = false;

/**
 * The placeholder `matchId` returned by `generateStaticParams` when the
 * artifact schedules no fixtures, so the off-season build still emits a
 * (notFound) page rather than failing on an empty params list. It starts
 * with an underscore, which no numeric `match_id` ever does.
 */
export const PLACEHOLDER_MATCH_ID = "_none";

/**
 * Finds one fixture by its `match_id`.
 *
 * @param artifact - The validated artifact to search.
 * @param matchId - The `match_id` to look up (the URL-decoded route param).
 * @returns The matching fixture, or `undefined` when the id is not present.
 * @throws Nothing.
 */
export function findFixture(
  artifact: Artifact,
  matchId: string,
): Fixture | undefined {
  return artifact.fixtures.find((fixture) => fixture.match_id === matchId);
}

/**
 * Finds one completed result by its `match_id`.
 *
 * @param artifact - The validated artifact to search.
 * @param matchId - The `match_id` to look up.
 * @returns The matching completed result, or `undefined` when not present.
 * @throws Nothing.
 */
export function findResult(
  artifact: Artifact,
  matchId: string,
): CompletedFixture | undefined {
  return artifact.results.find((result) => result.match_id === matchId);
}

/**
 * Lists the static params for the match detail route, in artifact order.
 *
 * @returns The artifact's fixture `match_id`s followed by its result
 *   `match_id`s as `{ matchId }` objects, or a single
 *   `{ matchId: PLACEHOLDER_MATCH_ID }` when both arrays are empty (the
 *   decision-7 off-season workaround).
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()` so a bad artifact fails the
 *   static-export build (see `@/data/loadArtifact`).
 */
export async function generateStaticParams(): Promise<
  Array<{ matchId: string }>
> {
  const artifact = await getArtifact();
  const ids = [
    ...artifact.fixtures.map((fixture) => fixture.match_id),
    ...artifact.results.map((result) => result.match_id),
  ];
  if (ids.length === 0) {
    return [{ matchId: PLACEHOLDER_MATCH_ID }];
  }
  return ids.map((matchId) => ({ matchId }));
}

/**
 * Builds the page `<title>` from the matched fixture or result.
 *
 * @param params.params - The awaited route params (`matchId`).
 * @returns For a fixture, "{team_a} vs {team_b} — {event}"; for a result,
 *   "{team_a} vs {team_b} — {event} (result)"; a generic title when the id
 *   is unknown (the off-season placeholder).
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 */
export async function generateMetadata({
  params,
}: {
  params: Promise<{ matchId: string }>;
}): Promise<Metadata> {
  const { matchId } = await params;
  const artifact = await getArtifact();
  const fixture = findFixture(artifact, matchId);
  if (fixture !== undefined) {
    return {
      title: `${fixture.team_a.name} vs ${fixture.team_b.name} — ${fixture.event}`,
    };
  }
  const result = findResult(artifact, matchId);
  if (result !== undefined) {
    return {
      title: `${result.team_a.name} vs ${result.team_b.name} — ${result.event} (result)`,
    };
  }
  return { title: "Match not found — VCT Predictor" };
}

/** Props of the synchronous page body (see `MatchPageBody`). */
export interface MatchPageBodyProps {
  /** The matched fixture to display. */
  fixture: Fixture;
  /** `artifact.intervals_present` for the artifact this fixture came from. */
  intervalsPresent: boolean;
  /** `artifact.knobs.n_samples` for the reconciliation note. */
  sampleCount: number;
  /** `artifact.generated_at` for the stale-artifact banner (P16). */
  generatedAt: string;
  /**
   * `artifact.display_levels.data_backing.limited_below_maps`, used only
   * to name the threshold in the full badge description.
   */
  limitedBelowMaps: number;
}

/**
 * The synchronous body of the match detail page: back link to the event,
 * `<h1>`, the metadata line, and the `headings`-on `MatchDetailView`.
 *
 * Extracted from the async page so the route test can await the async
 * `MatchPage` and render the synchronous element it resolves to (see the
 * route test's top-of-file note).
 *
 * @param props.fixture - The matched fixture to display.
 * @param props.intervalsPresent - `artifact.intervals_present`.
 * @param props.sampleCount - `artifact.knobs.n_samples`.
 * @param props.generatedAt - `artifact.generated_at`, forwarded to the
 *   stale-artifact banner rendered as the first child of `<main>` by
 *   `PageShell`.
 * @param props.limitedBelowMaps - `artifact.display_levels` data-backing
 *   threshold for the full badge description.
 * @returns The page shell with the Events tab marked current, the back link
 *   to the fixture's event page, `<h1>`, metadata line, full data-backing
 *   badge and composed match view.
 * @throws Error — propagated from `MatchDetailView` when the fixture's
 *   vectors are malformed (a bad fixture must fail the build, never render
 *   partially wrong).
 */
export function MatchPageBody({
  fixture,
  intervalsPresent,
  sampleCount,
  generatedAt,
  limitedBelowMaps,
}: MatchPageBodyProps): JSX.Element {
  return (
    <PageShell active="events" currentIs="section" generatedAt={generatedAt}>
      <Link
        href={eventHref(fixture.event_key)}
        className="text-sm text-muted hover:underline"
      >
        ← {fixture.event}
      </Link>
      <h1 className="flex flex-wrap items-baseline gap-x-2 text-2xl font-semibold">
        <TeamMark team={fixture.team_a} />
        <span className="text-muted">vs</span>
        <TeamMark team={fixture.team_b} />
      </h1>
      <p className="text-sm text-muted">
        {fixture.event} · {fixture.best_of} ·{" "}
        <FixtureTimestamp scheduledAt={fixture.scheduled_at} />
      </p>
      <DataBackingBadge
        backing={fixture.data_backing}
        teamAName={fixture.team_a.name}
        teamBName={fixture.team_b.name}
        variant="full"
        limitedBelowMaps={limitedBelowMaps}
      />
      <MatchDetailView
        fixture={fixture}
        intervalsPresent={intervalsPresent}
        sampleCount={sampleCount}
        headings
      />
      <p className="text-sm text-muted">
        <Link href={METHODOLOGY_HREF} className="hover:underline">
          How the predictions work
        </Link>
      </p>
    </PageShell>
  );
}

/** Props of the synchronous result page body (see `ResultPageBody`). */
export interface ResultPageBodyProps {
  /** The matched completed result to display. */
  result: CompletedFixture;
  /** `artifact.generated_at` for the stale-artifact banner. */
  generatedAt: string;
  /**
   * Which top-level tab owns this result: `"past"` when the result's event
   * is completed or missing, `"events"` otherwise (computed by the page).
   */
  activeTab: "events" | "past";
  /**
   * `artifact.display_levels.data_backing.limited_below_maps`, used only
   * to name the threshold in the full badge description.
   */
  limitedBelowMaps?: number;
}

/**
 * The synchronous body of a completed-match result page: back link to the
 * event, `<h1>`, metadata line, Bo5 caveat, the `headings`-on
 * `ResultDetailView`, and the methodology link.
 *
 * @param props.result - The matched completed result to display.
 * @param props.generatedAt - `artifact.generated_at`, forwarded to the
 *   stale-artifact banner rendered as the first child of `<main>` via
 *   `PageShell`.
 * @param props.activeTab - The nav tab to mark current (`"events"` or
 *   `"past"`), computed from the event's status.
 * @param props.limitedBelowMaps - Optional shipped data-backing threshold
 *   passed to the result view's full badge description.
 * @returns The page shell with the active sub-page tab, the back link to
 *   the event page and the result view.
 * @throws Error — propagated from `ResultDetailView` when the record is
 *   malformed (a bad record must fail the build, never render partially
 *   wrong).
 */
export function ResultPageBody({
  result,
  generatedAt,
  activeTab,
  limitedBelowMaps,
}: ResultPageBodyProps): JSX.Element {
  return (
    <PageShell active={activeTab} currentIs="section" generatedAt={generatedAt}>
      <Link
        href={eventHref(result.event_key)}
        className="text-sm text-muted hover:underline"
      >
        ← {result.event}
      </Link>
      <h1 className="flex flex-wrap items-baseline gap-x-2 text-2xl font-semibold">
        <TeamMark team={result.team_a} />
        <span className="text-muted">vs</span>
        <TeamMark team={result.team_b} />
      </h1>
      <p className="text-sm text-muted">
        {result.event} · {result.best_of} ·{" "}
        <FixtureTimestamp scheduledAt={result.scheduled_at} />
      </p>
      <Bo5Caveat
        unvalidated={result.forecast?.bo5_unvalidated ?? false}
      />
      <ResultDetailView
        result={result}
        headings
        limitedBelowMaps={limitedBelowMaps}
      />
      <p className="text-sm text-muted">
        <Link href={METHODOLOGY_HREF} className="hover:underline">
          How the predictions work
        </Link>
      </p>
    </PageShell>
  );
}

/**
 * Renders one match's detail page (a fixture or a completed result).
 *
 * @param params.params - The awaited route params (`matchId`).
 * @returns The `MatchPageBody` for a matched fixture, the
 *   `ResultPageBody` for a matched result, or `notFound()` when the id is
 *   in neither array.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 * @throws Error — propagated from `MatchDetailView` / `ResultDetailView`
 *   when the record is malformed (a bad record must fail the build, never
 *   render partially wrong).
 */
export default async function MatchPage({
  params,
}: {
  params: Promise<{ matchId: string }>;
}) {
  const { matchId } = await params;
  const artifact = await getArtifact();
  const fixture = findFixture(artifact, matchId);
  if (fixture !== undefined) {
    return (
      <MatchPageBody
        fixture={fixture}
        intervalsPresent={artifact.intervals_present}
        sampleCount={artifact.knobs.n_samples}
        generatedAt={artifact.generated_at}
        limitedBelowMaps={
          artifact.display_levels.data_backing.limited_below_maps
        }
      />
    );
  }
  const result = findResult(artifact, matchId);
  if (result === undefined) {
    notFound();
  }
  const activeTab = navSectionForEvent(findEvent(artifact, result.event_key));
  return (
    <ResultPageBody
      result={result}
      generatedAt={artifact.generated_at}
      activeTab={activeTab}
      limitedBelowMaps={
        artifact.display_levels.data_backing.limited_below_maps
      }
    />
  );
}
