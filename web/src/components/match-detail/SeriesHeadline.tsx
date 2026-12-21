/*
 * SeriesHeadline.tsx — the series-level headline for the P12 match-detail
 * Tier A panel (roadmap P12; presentation_layer.md §7.2 Tier A: "The series
 * scoreline distribution from `overall.series_probabilities`, with
 * `p_a_wins_series` as the headline").
 *
 * ## Favourite selection convention (P11's assumption 4, reused verbatim)
 *
 * The favourite is whichever side of `p_a_wins_series` sits above 0.5:
 * team_a when `p_a_wins_series > 0.5`, team_b when `< 0.5`. Exactly 0.5 is
 * deliberately NOT an implicit fallthrough to a team: it is a genuine coin
 * flip, so the headline says "Even matchup — 50%" and names neither team.
 * Claiming a favourite at exactly 0.5 would overstate the model's
 * information (presentation_layer.md §9 "no manufactured drama").
 *
 * ## Percentage convention
 *
 * The displayed percentage is always the favourite's own series win
 * probability, rounded to whole percent: `p_a_wins_series` for team_a and
 * its complement `1 − p_a_wins_series` for team_b. So `0.55` renders
 * "Team Alpha favoured — 55% to win the series" and `0.45` renders
 * "Team Bravo favoured — 55% to win the series".
 *
 * ## Why these two helpers live here and are reused by FavouriteFlipNote
 *
 * P12 assumption 7 forbids importing the P11 `FavouriteBadge` helpers across
 * sibling feature-component trees, and P11's own precedent duplicated its
 * `formatPercent` rather than sharing one. Inside THIS subtree there is a
 * second consumer — item 5's `FavouriteFlipNote` needs the same side
 * classification and the same whole-percent formatting — and the plan's
 * item 5 explicitly says to derive the flipped side "with the same
 * favourite-side helper as item 2". The helpers are therefore defined ONCE
 * here, exported for the sibling file and its unit tests, and deliberately
 * NOT re-exported from the `match-detail` barrel (internal-only surface).
 *
 * ## Colour and side mark
 *
 * The favourite's name sits in a `[data-side]` span preceded by a
 * `SideSwatch`, which paints the A/B TEAM COLOUR from the enclosing
 * `.vct-team-scope` while the position wrapper records which side it is
 * (the named team really is team A or team B, not "the favourite"). The
 * visible name is the label channel and is ordinary text colour — team
 * colour is never applied to text. The word "favoured" and the percentage
 * carry the favourite claim, so colour never acquires a second meaning
 * (tokens.md "A/B"). The even case names no team and shows no swatch.
 */

import type { JSX } from "react";

import { SideSwatch } from "@/components/team";

/** Props of the series headline (see component doc). */
export interface SeriesHeadlineProps {
  /** Team A's display name (the first/left team — position, not favourite). */
  teamAName: string;
  /** Team B's display name (the second/right team — position, not favourite). */
  teamBName: string;
  /**
   * The wire value `overall.p_a_wins_series`: team A's probability of
   * winning the series, normally in [0, 1].
   */
  pAWinsSeries: number;
}

/**
 * Which side the series favourite is on, or the neutral tie case: `"a"` when
 * `pAWinsSeries > 0.5`, `"b"` when `< 0.5`, `"even"` at exactly 0.5 (or a
 * non-finite value, which is outside the schema's domain but must not
 * silently resolve to a team).
 */
export type SeriesFavouriteSide = "a" | "b" | "even";

/**
 * Classifies a series win probability into the favourite side (see the
 * `SeriesFavouriteSide` doc and the top-of-file selection convention).
 *
 * @param pAWinsSeries - Team A's win probability, normally in [0, 1]; any
 *   non-finite value is treated as the neutral tie case rather than
 *   defaulting to a team.
 * @returns `"a"` above 0.5, `"b"` below 0.5, `"even"` at exactly 0.5 or when
 *   the value is not finite.
 * @throws Nothing.
 */
export function favouriteSide(pAWinsSeries: number): SeriesFavouriteSide {
  if (!Number.isFinite(pAWinsSeries) || pAWinsSeries === 0.5) {
    return "even";
  }
  return pAWinsSeries > 0.5 ? "a" : "b";
}

/**
 * Formats a probability as a whole-percent string, e.g. 0.55 -> "55%".
 *
 * Deliberately local rather than importing `pct` from
 * `components/charts/svgSupport.tsx`: that module is chart-internal support
 * (not re-exported from the charts barrel) and a component import of chart
 * internals would couple two sibling trees sideways. The rule is one line
 * and its rounding behaviour is pinned by tests.
 *
 * @param probability - A probability in [0, 1] to render.
 * @returns `${Math.round(probability * 100)}%` (ties round away from zero,
 *   matching the chart primitives' percentage labels).
 * @throws Nothing.
 */
export function formatPercent(probability: number): string {
  return `${Math.round(probability * 100)}%`;
}

/**
 * Renders the series headline: which team the model favours and its whole
 * percent chance of winning the series (see the top-of-file convention).
 *
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @param props.pAWinsSeries - `overall.p_a_wins_series` for the fixture.
 * @returns A single prominent `<p>`: "«name» favoured — «pct»% to win the
 *   series", or the neutral "Even matchup — 50% to win the series" at
 *   exactly 0.5 (no team named). Never uses colour as the favourite signal.
 * @throws Nothing — `favouriteSide` and `formatPercent` are total functions
 *   over `number`.
 */
export function SeriesHeadline({
  teamAName,
  teamBName,
  pAWinsSeries,
}: SeriesHeadlineProps): JSX.Element {
  const side = favouriteSide(pAWinsSeries);

  if (side === "even") {
    return (
      <p className="text-xl font-semibold">
        Even matchup — {formatPercent(0.5)} to win the series
      </p>
    );
  }

  const favouriteName = side === "a" ? teamAName : teamBName;
  const favouriteProbability = side === "a" ? pAWinsSeries : 1 - pAWinsSeries;

  return (
    <p className="text-xl font-semibold">
      <span data-side={side}>
        <SideSwatch side={side} />
        {favouriteName}
      </span>
      {" favoured — "}
      {formatPercent(favouriteProbability)} to win the series
    </p>
  );
}
