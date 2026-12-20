/*
 * app/methodology/page.tsx — the static methodology route (P21b, §7.3).
 *
 * A Server Component that calls `getArtifact()` uncaught (the Q3 contract:
 * a bad artifact fails `next build`) and renders the synchronous
 * `MethodologyBody`. The body is split out exactly like `MatchPageBody`
 * so tests can render it with hand-modified artifacts.
 */

import type { Metadata } from "next";
import Link from "next/link";
import type { JSX } from "react";

import { ArtifactStateNotices } from "@/components/artifact-state";
import {
  ArchitectureSection,
  DailyRetrainSection,
  MetricsEmpty,
  MetricsTables,
  PastForecastsSection,
  readMetricsSummary,
  ScaleCaveat,
  Specifics,
} from "@/components/methodology";
import { getArtifact } from "@/data/loadArtifact";
import type { Artifact } from "@/data/loadArtifact";

export const metadata: Metadata = {
  title: "Methodology — VCT Predictor",
  description:
    "How the VCT Predictor's model forecasts matches across the four VCT " +
    "leagues and the international events, and what to keep in mind when " +
    "reading it.",
};

/** The fixed `id` of the metrics section's `<h2>`. */
const HOW_WELL_HEADING_ID = "methodology-how-well";

/** Props of the synchronous methodology body (see `MethodologyBody`). */
export interface MethodologyBodyProps {
  /** The validated artifact to render from. */
  artifact: Artifact;
}

/**
 * The synchronous body of the methodology page.
 *
 * @param props.artifact - The validated artifact.
 * @returns The `<main>` with the shared notices, a back link, the `<h1>`
 *   and the sections (architecture, forecasts, daily retrain, metrics or
 *   the empty state, the conditional specifics with `metricsPresent`
 *   tied to `summary !== null`, and the scale caveat).
 * @throws Error - Propagated from `readMetricsSummary` when `metrics` is
 *   non-empty but malformed (a Python/TypeScript contract drift).
 */
export function MethodologyBody({
  artifact,
}: MethodologyBodyProps): JSX.Element {
  const summary = readMetricsSummary(artifact.metrics);

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-6 p-8 font-sans">
      <ArtifactStateNotices generatedAt={artifact.generated_at} />
      <Link href="/" className="text-sm text-muted hover:underline">
        ← All fixtures
      </Link>
      <h1 className="text-2xl font-semibold">How the predictions work</h1>

      <ArchitectureSection />

      <PastForecastsSection />

      <DailyRetrainSection />

      <section aria-labelledby={HOW_WELL_HEADING_ID}>
        <h2 id={HOW_WELL_HEADING_ID} className="text-lg font-semibold">
          How well it does
        </h2>
        {summary === null ? (
          <MetricsEmpty />
        ) : (
          <MetricsTables
            summary={summary}
            artifactModelVersion={artifact.model_version}
          />
        )}
      </section>

      <Specifics
        nSamples={artifact.knobs.n_samples}
        topN={artifact.knobs.top_n}
        intervalsPresent={artifact.intervals_present}
        metricsPresent={summary !== null}
      />

      <ScaleCaveat summary={summary} />
    </main>
  );
}

/**
 * Renders the methodology page.
 *
 * @returns The `MethodologyBody` for the loaded artifact.
 * @throws ArtifactLoadError / ArtifactValidationError / ArtifactSourceError
 *   — propagated uncaught from `getArtifact()` so a bad artifact fails the
 *   static-export build.
 * @throws Error - Propagated from `MethodologyBody` when `metrics` is
 *   non-empty but malformed.
 */
export default async function MethodologyPage() {
  const artifact = await getArtifact();
  return <MethodologyBody artifact={artifact} />;
}
