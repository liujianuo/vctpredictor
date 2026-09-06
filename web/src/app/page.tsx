import { getArtifact } from "@/data/loadArtifact";

/**
 * Home page (roadmap P8 — scaffold milestone only; product screens are
 * P9–P15).
 *
 * This page exists to (a) prove the static-export toolchain end to end and
 * (b) make boundary validation happen at BUILD time: `getArtifact()` is
 * called from this Server Component's top-level render, which `next build
 * --output export` evaluates during static generation. The call is
 * DELIBERATELY not wrapped in try/catch — an uncaught ajv validation
 * failure (or a missing/corrupt bundled artifact) fails `next build`
 * loudly with the validator's path-and-message instead of shipping a page
 * rendered from half-valid data (decision Q3, plan checklist #7). The
 * rendered output below is a plain data summary, not a product screen.
 *
 * @returns The statically rendered home page JSX.
 */
export default async function Home() {
  const artifact = await getArtifact();

  const fixtureSummary = artifact.fixtures.map((fixture) => ({
    id: fixture.match_id,
    event: fixture.event,
    bestOf: fixture.best_of,
    teamA: fixture.team_a.name,
    teamB: fixture.team_b.name,
    scheduledAt: fixture.scheduled_at,
  }));

  return (
    <main className="flex min-h-screen flex-col items-center gap-8 p-8 font-sans">
      <h1 className="text-2xl font-semibold">VCT Predictor — artifact summary</h1>
      <section className="w-full max-w-3xl rounded-lg border border-zinc-300 p-6 dark:border-zinc-700">
        <h2 className="mb-3 text-lg font-medium">Artifact</h2>
        <dl className="grid grid-cols-2 gap-2 text-sm">
          <dt className="text-zinc-600 dark:text-zinc-400">dataset_version</dt>
          <dd>{artifact.dataset_version}</dd>
          <dt className="text-zinc-600 dark:text-zinc-400">model_version</dt>
          <dd>{artifact.model_version}</dd>
          <dt className="text-zinc-600 dark:text-zinc-400">generated_at</dt>
          <dd>{artifact.generated_at}</dd>
          <dt className="text-zinc-600 dark:text-zinc-400">intervals_present</dt>
          <dd>{artifact.intervals_present ? "true" : "false"}</dd>
          <dt className="text-zinc-600 dark:text-zinc-400">fixtures</dt>
          <dd>{artifact.fixtures.length}</dd>
        </dl>
      </section>
      <section className="w-full max-w-3xl rounded-lg border border-zinc-300 p-6 dark:border-zinc-700">
        <h2 className="mb-3 text-lg font-medium">Fixtures (summary)</h2>
        <ul className="flex flex-col gap-2 text-sm">
          {fixtureSummary.map((fixture) => (
            <li key={fixture.id} className="rounded bg-zinc-50 p-2 dark:bg-zinc-900">
              {fixture.teamA} vs {fixture.teamB} — {fixture.bestOf} (
              {fixture.event}) — {fixture.scheduledAt}
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
