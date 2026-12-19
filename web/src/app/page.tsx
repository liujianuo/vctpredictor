import { ArtifactStateNotices } from "@/components/artifact-state";
import { FixtureList } from "@/components/fixtures";
import {
  ForecastKindBadge,
  ResultsList,
} from "@/components/results";
import { getArtifact } from "@/data/loadArtifact";
import Link from "next/link";
import { METHODOLOGY_HREF, PAST_FORECASTS_HREF } from "@/routes";

/**
 * Home page — the P11 fixture list screen plus the P34 Results section
 * (roadmap P11/P34; presentation_layer.md §7.1, §7.4).
 *
 * The `<h1>` is "VCT Predictor". Below it are two fixed-order sections:
 * "Upcoming fixtures" (the existing `FixtureList`, or the designed
 * off-season `EmptyState` when the artifact schedules none) and "Results"
 * (the intro copy, the Live/Retrospective legend, a link to the
 * past-forecasts methodology anchor, and the event-grouped `ResultsList`).
 *
 * `getArtifact()` is still called from this Server Component's top-level
 * render, which `next build --output export` evaluates during static
 * generation, so boundary validation still happens at BUILD time. The call
 * remains DELIBERATELY uncaught — an uncaught ajv validation failure (or a
 * missing/corrupt bundled artifact) fails `next build` loudly with the
 * validator's path-and-message instead of shipping a page rendered from
 * half-valid data (decision Q3). This page is now a real product screen
 * rather than the P8 scaffold proof, but that build-time validation contract
 * is unchanged.
 *
 * The page itself stays a Server Component: only the scheduled-time leaf
 * (`FixtureTimestamp`, inside `FixtureList`) is a `"use client"` component,
 * because decision G needs the browser's timezone after hydration.
 *
 * P16 renders the shared `ArtifactStateNotices` as the FIRST child of
 * `<main>` (before the `<h1>`), so the client-side stale-artifact banner
 * appears on this screen without changing the Q3 build-time contract: a
 * missing or schema-invalid artifact still fails `next build` loudly.
 *
 * @returns The statically rendered fixture-list page JSX.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()` so a bad artifact fails the
 *   static-export build (see `@/data/loadArtifact` for the full contract).
 */
export default async function Home() {
  const artifact = await getArtifact();

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-6 p-8 font-sans">
      <ArtifactStateNotices generatedAt={artifact.generated_at} />
      <h1 className="text-2xl font-semibold">VCT Predictor</h1>
      <p className="text-sm text-muted">
        <Link href={METHODOLOGY_HREF} className="hover:underline">
          How the predictions work
        </Link>
      </p>
      <section aria-labelledby="home-upcoming" className="flex flex-col gap-3">
        <h2 id="home-upcoming" className="text-lg font-semibold">
          Upcoming fixtures
        </h2>
        <FixtureList fixtures={artifact.fixtures} />
      </section>
      <section aria-labelledby="home-results" className="flex flex-col gap-3">
        <h2 id="home-results" className="text-lg font-semibold">
          Results
        </h2>
        <p className="text-sm text-muted">
          Finished matches, each shown with the forecast the model made
          before it was played.
        </p>
        <p>
          <ForecastKindBadge kind="live" showExplanation />
        </p>
        <p>
          <ForecastKindBadge kind="retrospective" showExplanation />
        </p>
        <p className="text-sm text-muted">
          <Link href={PAST_FORECASTS_HREF} className="hover:underline">
            How past forecasts were made
          </Link>
        </p>
        <ResultsList results={artifact.results} />
      </section>
    </main>
  );
}
