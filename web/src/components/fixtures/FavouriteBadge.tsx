/*
 * FavouriteBadge.tsx — the favourite-with-probability row element for the
 * P11 fixture-list screen (roadmap P11; presentation_layer.md §7.1: "the
 * favourite with `p_a_wins_series`").
 *
 * ## Favourite selection convention (assumption 4, approved)
 *
 * The favourite is whichever side of `p_a_wins_series` is above 0.5:
 * team_a when `p_a_wins_series > 0.5`, team_b when `< 0.5`. The exactly-0.5
 * case is deliberately NOT an implicit fallthrough: it is a genuine tie and
 * renders a neutral "Even matchup — 50%" label that names neither team,
 * because claiming a favourite at an exact coin flip would overstate the
 * model's information.
 *
 * ## Percentage convention
 *
 * The displayed percentage is always the favourite's own win probability,
 * rounded to whole percent: `p_a_wins_series` for team_a, and its complement
 * `1 - p_a_wins_series` for team_b. Example: `p_a_wins_series = 0.55` renders
 * "Team Alpha 55%"; `p_a_wins_series = 0.45` renders "Team Bravo 55%".
 *
 * ## Colour is deliberately NOT the favourite channel
 *
 * `--vct-color-team-a` / `--vct-color-team-b` are reserved for A/B position
 * (tokens.md "A/B"); repurposing them to mean "favourite" would make the
 * colour carry two meanings. The favourite is carried instead by the visible
 * "Favourite" word plus the team name and percentage, on neutral surface
 * styling. `--vct-color-accent` is likewise not spent here (it is reserved
 * for the ranked veto list, §9).
 */

import type { JSX } from "react";

/** Props of the favourite badge (see component doc). */
export interface FavouriteBadgeProps {
  /** Team A's display name (the left/first team — position, not favourite). */
  teamAName: string;
  /** Team B's display name (the right/second team — position, not favourite). */
  teamBName: string;
  /**
   * The wire value `overall.p_a_wins_series`: team A's probability of
   * winning the series, in [0, 1].
   */
  pAWinsSeries: number;
}

/**
 * Which side the favourite is on, or the neutral tie case.
 *
 * `"a"` when `pAWinsSeries > 0.5`, `"b"` when `< 0.5`, `"even"` at exactly
 * 0.5 (or a non-finite value, which is outside the schema's domain but must
 * not silently resolve to a team).
 */
export type FavouriteSide = "a" | "b" | "even";

/**
 * Classifies a series win probability into the favourite side (see the
 * `FavouriteSide` doc and the top-of-file selection convention).
 *
 * @param pAWinsSeries - Team A's win probability, normally in [0, 1]; any
 *   non-finite value is treated as the neutral tie case rather than
 *   defaulting to a team.
 * @returns `"a"` above 0.5, `"b"` below 0.5, `"even"` at exactly 0.5 or
 *   when the value is not finite.
 * @throws Nothing.
 */
export function favouriteSide(pAWinsSeries: number): FavouriteSide {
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
 * (not re-exported from the charts barrel) and a fixtures -> charts-internals
 * import would couple two sibling feature trees sideways. The formatting rule
 * is one line and the rounding behaviour is pinned by tests.
 *
 * @param probability - A probability in [0, 1] to render.
 * @returns `${Math.round(probability * 100)}%` (ties round away from zero,
 *   matching the chart primitives' percentage labels).
 * @throws Nothing.
 */
function formatPercent(probability: number): string {
  return `${Math.round(probability * 100)}%`;
}

/**
 * Renders the fixture's favoured team and its win probability (assumption 4).
 *
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @param props.pAWinsSeries - `overall.p_a_wins_series` for the fixture.
 * @returns A `<span>` containing the visible "Favourite" label and either
 *   "«name» «pct»%", or the neutral "Even matchup — 50%" text at exactly
 *   0.5 (no team named). Never renders team-a/team-b colour as the favourite
 *   signal.
 * @throws Nothing — the pure selection function and percentage formatter
 *   cannot throw.
 */
export function FavouriteBadge({
  teamAName,
  teamBName,
  pAWinsSeries,
}: FavouriteBadgeProps): JSX.Element {
  const side = favouriteSide(pAWinsSeries);

  if (side === "even") {
    return (
      <span className="inline-flex flex-wrap items-baseline gap-x-1 text-sm text-muted">
        <span className="font-medium">Even matchup</span>
        <span>— {formatPercent(0.5)}</span>
      </span>
    );
  }

  const favouriteName = side === "a" ? teamAName : teamBName;
  const favouriteProbability = side === "a" ? pAWinsSeries : 1 - pAWinsSeries;

  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-1 text-sm text-muted">
      <span className="font-medium">Favourite</span>
      <span>
        {favouriteName} {formatPercent(favouriteProbability)}
      </span>
    </span>
  );
}
