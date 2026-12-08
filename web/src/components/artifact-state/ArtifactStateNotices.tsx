/*
 * ArtifactStateNotices.tsx — the P16 shared server wrapper for the
 * whole-artifact state notices (roadmap P16; plan item 4).
 *
 * One Server Component renders the client-side `StaleArtifactBanner` leaf, so
 * every page renders the SAME notice through ONE code path rather than each
 * page importing the banner itself. It deliberately lives here rather than in
 * `layout.tsx`: calling `getArtifact()` from the layout would add a third
 * load path, and the existing route tests render pages, not the layout.
 */

import type { JSX } from "react";

import { FreshnessLine } from "./FreshnessLine";
import { StaleArtifactBanner } from "./StaleArtifactBanner";

/** Props of the artifact-state notices wrapper (see component doc). */
export interface ArtifactStateNoticesProps {
  /**
   * The artifact's `generated_at` wire value, forwarded unchanged to the
   * stale banner (which judges staleness against the viewer's clock).
   */
  generatedAt: string;
}

/**
 * Renders the whole-artifact state notices for a page. P16 added the
 * stale-artifact banner; P25 adds the always-visible server-rendered
 * freshness line as a sibling, so every page picks up both through one
 * code path.
 *
 * @param props.generatedAt - The artifact's `generated_at` wire value.
 * @returns The `StaleArtifactBanner` (which renders nothing on the server
 *   and nothing when the artifact is fresh on the client) followed by the
 *   `FreshnessLine` (which always renders, server-side).
 * @throws Nothing — both leaves are total over their inputs.
 */
export function ArtifactStateNotices({
  generatedAt,
}: ArtifactStateNoticesProps): JSX.Element {
  return (
    <>
      <StaleArtifactBanner generatedAt={generatedAt} />
      <FreshnessLine generatedAt={generatedAt} />
    </>
  );
}
