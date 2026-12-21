/*
 * OverallResultPanel.tsx — the P12 match-detail Tier A container (roadmap
 * P12; presentation_layer.md §7.2 "Tier A — the overall result").
 *
 * Composes the four Tier-A elements in the order §7.2 implies, each fed its
 * own narrow slice of the fixture (the same narrow-prop pattern P11's
 * `FixtureRow` uses to compose `FavouriteBadge` / `FixtureTimestamp` /
 * the veto-impact indicator):
 *
 *   1. `FavouriteFlipNote`  — the conditional headline claim, FIRST, so a
 *      flipped top-ranked veto is not buried beneath the chart (§7.2).
 *   2. `SeriesHeadline`     — `overall.p_a_wins_series`, the favourite.
 *   3. `SeriesDistributionChart` — `overall.series_probabilities` with the
 *      `veto_sensitivity` bands as extent plus the `mean_band_width` scalar
 *      and the marginal-not-joint caption.
 *   4. `EpistemicMapUncertainty` — `overall.per_map` rows with the always-
 *      visible `n_games_backing` counts and the epistemic intervals when
 *      present.
 *
 * ## Scope
 *
 * A flat, always-fully-rendered panel: no disclosure/expand behaviour (that
 * is P13a's ranked-list concern), no Tier B map leverage (P14), and no
 * Tier C ranked veto list (P13a/P13b). P12 also wires no route and no page
 * (assumption 1) — this container is a reusable, fully-tested component that
 * a later milestone hosts behind `/matches/[id]`.
 *
 * ## `intervalsPresent` is a caller-supplied prop (assumption 3)
 *
 * The wire contract puts `intervals_present` on `Artifact`, not on
 * `Fixture`, and §6 requires derived fields to have exactly one
 * implementation (the Python `presentation/derived.py`). This container
 * therefore takes `intervalsPresent` as an explicit second prop and passes
 * it straight down — it never scans `per_map` for nulls to re-derive it.
 * A future page passes `artifact.intervals_present`.
 *
 * ## Import paths
 *
 * Sibling files are imported relatively (`.`, `./X`) and the P10 primitives
 * through the charts barrel; no component is imported from the P11
 * `components/fixtures/` tree (assumption 7 — the few duplicated lines live
 * inside this subtree instead, so the two feature trees never couple
 * sideways).
 */

import type { JSX } from "react";

import type { Fixture } from "@/data/loadArtifact";

import { EpistemicMapUncertainty } from "./EpistemicMapUncertainty";
import { FavouriteFlipNote } from "./FavouriteFlipNote";
import { SeriesDistributionChart } from "./SeriesDistributionChart";
import { SeriesHeadline } from "./SeriesHeadline";

/** Props of the overall-result panel (see component doc). */
export interface OverallResultPanelProps {
  /**
   * The fixture to render: one entry of `Artifact.fixtures`. This panel
   * reads `team_a.name`, `team_b.name`, `scoreline_labels`,
   * `overall.p_a_wins_series`, `overall.series_probabilities`,
   * `overall.veto_sensitivity` and `overall.per_map`, plus
   * `top_vetos[0]`. It does not read `outcome_order` itself — the
   * `scoreline_labels` are the parallel display form of it.
   */
  fixture: Fixture;
  /**
   * `artifact.intervals_present`, passed through to the per-map section so
   * it can state explicitly when interval estimates are missing. Supplied by
   * the caller; deliberately NOT re-derived from `per_map` here (assumption
   * 3).
   */
  intervalsPresent: boolean;
}

/**
 * Renders the complete Tier-A overall-result panel for one fixture (see the
 * top-of-file composition order and scope notes).
 *
 * @param props.fixture - The fixture whose overall result is displayed.
 * @param props.intervalsPresent - `artifact.intervals_present` for the
 *   artifact this fixture came from.
 * @returns A layout `<div>` stacking the four Tier-A sections: the
 *   conditional flip note, the series headline, the scoreline distribution
 *   with its bands/scalar/caption, and the per-map epistemic section. No
 *   wrapping element hides any child `<svg>` `<title>`, so every chart's
 *   accessibility fallback stays in the tree.
 * @throws Error — propagated from `SeriesDistributionChart` when the fixture's
 *   scoreline probabilities/labels/bands are not parallel, or from
 *   `EpistemicMapUncertainty` when a per-map vector is not 4 entries long
 *   (both are "the payload and the view disagree" failures that must not
 *   render silently wrong).
 */
export function OverallResultPanel({
  fixture,
  intervalsPresent,
}: OverallResultPanelProps): JSX.Element {
  const { overall } = fixture;

  return (
    <div className="flex flex-col gap-6">
      <FavouriteFlipNote
        topVeto={fixture.top_vetos[0]}
        teamAName={fixture.team_a.name}
        teamBName={fixture.team_b.name}
      />
      <SeriesHeadline
        teamAName={fixture.team_a.name}
        teamBName={fixture.team_b.name}
        pAWinsSeries={overall.p_a_wins_series}
      />
      <SeriesDistributionChart
        probabilities={overall.series_probabilities}
        labels={fixture.scoreline_labels}
        bandLow={overall.veto_sensitivity.unweighted_band_low}
        bandHigh={overall.veto_sensitivity.unweighted_band_high}
        meanBandWidth={overall.veto_sensitivity.mean_band_width}
        vetoImpact={fixture.veto_impact}
      />
      <EpistemicMapUncertainty
        perMap={overall.per_map}
        teamAName={fixture.team_a.name}
        teamBName={fixture.team_b.name}
        intervalsPresent={intervalsPresent}
      />
    </div>
  );
}
