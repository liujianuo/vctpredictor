import { ArtifactStateNotices } from "@/components/artifact-state";
import { FixtureList } from "@/components/fixtures";
import { getArtifact } from "@/data/loadArtifact";
import Link from "next/link";
import { METHODOLOGY_HREF } from "@/routes";

/**
 * Home page — the P11 fixture list screen (roadmap P11;
 * presentation_layer.md §7.1).
 *
 * Renders the artifact's upcoming fixtures as a list of rows (team names,
 * event, best-of, favourite with its win probability, scheduled time in the
 * viewer's timezone, and a compact veto-sensitivity indicator), or the
 * designed off-season empty state when the artifact schedules none.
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
      <h1 className="text-2xl font-semibold">Upcoming fixtures</h1>
      <p className="text-sm text-muted">
        <Link href={METHODOLOGY_HREF} className="hover:underline">
          How the predictions work
        </Link>
      </p>
      <FixtureList fixtures={artifact.fixtures} />
    </main>
  );
}
