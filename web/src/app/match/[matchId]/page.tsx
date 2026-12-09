/*
 * app/match/[matchId]/page.tsx — the P15b match detail route.
 *
 * Statically generates one page per artifact fixture (decision P15b):
 * `generateStaticParams` lists the artifact's `match_id`s in artifact order,
 * `dynamicParams = false` forbids any id not in that list, and the page
 * itself looks the id up in the same artifact and calls `notFound()` when it
 * is missing (the off-season placeholder, below).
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
 * When the artifact schedules no fixtures, `generateStaticParams` therefore
 * returns one placeholder param `{ matchId: PLACEHOLDER_MATCH_ID }` instead
 * of an empty list, and the page calls `notFound()` for that (and any) id
 * that is not in the artifact. The placeholder string is never a valid
 * `match_id` (real ids are numeric, so a leading underscore cannot
 * collide), and `notFound()` during prerender is tolerated by the static
 * export (verified in the task-075 BUILD note). No runtime fetch is
 * involved.
 */

import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import type { JSX } from "react";

import { ArtifactStateNotices } from "@/components/artifact-state";
import { FixtureTimestamp } from "@/components/fixtures";
import { MatchDetailView } from "@/components/match-detail";
import { getArtifact } from "@/data/loadArtifact";
import type { Artifact, Fixture } from "@/data/loadArtifact";
import { METHODOLOGY_HREF } from "@/routes";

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
 * Lists the static params for the match detail route, in artifact order.
 *
 * @returns The artifact's `match_id`s as `{ matchId }` objects in fixture
 *   order, or a single `{ matchId: PLACEHOLDER_MATCH_ID }` when the artifact
 *   schedules none (the decision-7 off-season workaround).
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()` so a bad artifact fails the
 *   static-export build (see `@/data/loadArtifact`).
 */
export async function generateStaticParams(): Promise<
  Array<{ matchId: string }>
> {
  const artifact = await getArtifact();
  if (artifact.fixtures.length === 0) {
    return [{ matchId: PLACEHOLDER_MATCH_ID }];
  }
  return artifact.fixtures.map((fixture) => ({ matchId: fixture.match_id }));
}

/**
 * Builds the page `<title>` from the matched fixture.
 *
 * @param params.params - The awaited route params (`matchId`).
 * @returns A title "{team_a} vs {team_b} — {event}", or a generic title when
 *   the id is unknown (the off-season placeholder).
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
  if (fixture === undefined) {
    return { title: "Match not found — VCT Predictor" };
  }
  return {
    title: `${fixture.team_a.name} vs ${fixture.team_b.name} — ${fixture.event}`,
  };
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
}

/**
 * The synchronous body of the match detail page: back link, `<h1>`, the
 * metadata line, and the `headings`-on `MatchDetailView`.
 *
 * Extracted from the async page so the route test can await the async
 * `MatchPage` and render the synchronous element it resolves to (see the
 * route test's top-of-file note).
 *
 * @param props.fixture - The matched fixture to display.
 * @param props.intervalsPresent - `artifact.intervals_present`.
 * @param props.sampleCount - `artifact.knobs.n_samples`.
 * @param props.generatedAt - `artifact.generated_at`, forwarded to the
 *   stale-artifact banner rendered as the first child of `<main>`.
 * @returns The page `<main>` with the stale-artifact banner, the back link,
 *   `<h1>`, metadata line and composed match view, using the same container
 *   classes as `app/page.tsx`.
 * @throws Error — propagated from `MatchDetailView` when the fixture's
 *   vectors are malformed (a bad fixture must fail the build, never render
 *   partially wrong).
 */
export function MatchPageBody({
  fixture,
  intervalsPresent,
  sampleCount,
  generatedAt,
}: MatchPageBodyProps): JSX.Element {
  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-6 p-8 font-sans">
      <ArtifactStateNotices generatedAt={generatedAt} />
      <Link href="/" className="text-sm text-muted hover:underline">
        ← All fixtures
      </Link>
      <h1 className="flex flex-wrap items-baseline gap-x-2 text-2xl font-semibold">
        <span className="vct-side-a">{fixture.team_a.name}</span>
        <span className="text-muted">vs</span>
        <span className="vct-side-b">{fixture.team_b.name}</span>
      </h1>
      <p className="text-sm text-muted">
        {fixture.event} · {fixture.best_of} ·{" "}
        <FixtureTimestamp scheduledAt={fixture.scheduled_at} />
      </p>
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
    </main>
  );
}

/**
 * Renders one match's detail page.
 *
 * @param params.params - The awaited route params (`matchId`).
 * @returns The `MatchPageBody` for the matched fixture, or `notFound()` when
 *   the id is not in the artifact.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()`.
 * @throws Error — propagated from `MatchDetailView` when the fixture's
 *   vectors are malformed (a bad fixture must fail the build, never render
 *   partially wrong).
 */
export default async function MatchPage({
  params,
}: {
  params: Promise<{ matchId: string }>;
}) {
  const { matchId } = await params;
  const artifact = await getArtifact();
  const fixture = findFixture(artifact, matchId);
  if (fixture === undefined) {
    notFound();
  }

  return (
    <MatchPageBody
      fixture={fixture}
      intervalsPresent={artifact.intervals_present}
      sampleCount={artifact.knobs.n_samples}
      generatedAt={artifact.generated_at}
    />
  );
}
