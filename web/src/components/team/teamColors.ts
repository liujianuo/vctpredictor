/*
 * teamColors.ts — conversion of per-record contract team colours into CSS
 * custom properties (task 128 / P40, design decision D3).
 *
 * TypeScript never does colour maths: it copies the shipped
 * `Team.color.light` / `Team.color.dark` hex strings into inline custom
 * properties, and `tokens.css` section 3b resolves them per theme. Both
 * variants are always written, even when the colour is null, because
 * custom properties inherit: an omitted property would silently pick up
 * another team's colour from an enclosing `.vct-team-scope`.
 */

import type { CSSProperties } from "react";

import type { Team, TeamColor } from "@/data/loadArtifact";

/** Class placed on the element that carries the A/B team colour scope. */
export const TEAM_SCOPE_CLASS = "vct-team-scope";

/** The neutral fallback reference used for a null team colour. */
const NEUTRAL_VAR = "var(--vct-color-team-neutral)";

/** A plain custom-property map before it is typed for React's `style`. */
type CustomPropertyMap = Record<`--${string}`, string>;

/**
 * Builds the two inline custom properties for one team colour.
 *
 * @param prefix - CSS custom-property prefix (e.g. `"vct-team"` for a
 *   `TeamMark`, `"vct-team-a"` for team A in a scope).
 * @param color - The record's `TeamColor` pair, or null when the team has
 *   no shipped colour (both properties then carry the neutral token
 *   reference).
 * @returns A custom-property map with exactly `--<prefix>-light` and
 *   `--<prefix>-dark`: the contract hex strings verbatim, or both
 *   `"var(--vct-color-team-neutral)"` when `color` is null.
 * @throws Nothing — reads two string fields or substitutes the fallback.
 */
function rawTeamColorVars(
  prefix: string,
  color: TeamColor | null,
): CustomPropertyMap {
  const light = color === null ? NEUTRAL_VAR : color.light;
  const dark = color === null ? NEUTRAL_VAR : color.dark;
  return {
    [`--${prefix}-light`]: light,
    [`--${prefix}-dark`]: dark,
  };
}

/**
 * Returns the inline style with `--<prefix>-light` / `--<prefix>-dark`
 * custom properties for one team colour (see module doc).
 *
 * @param prefix - CSS custom-property prefix, e.g. `"vct-team"` or
 *   `"vct-team-a"`.
 * @param color - The record's `TeamColor` pair, or null for the neutral
 *   fallback in both themes.
 * @returns A React `CSSProperties` object with exactly two custom
 *   properties, always both set.
 * @throws Nothing.
 */
export function teamColorVars(
  prefix: string,
  color: TeamColor | null,
): CSSProperties {
  return rawTeamColorVars(prefix, color) as unknown as CSSProperties;
}

/**
 * Returns the inline style for a match/result team-colour scope: the merge
 * of team A's and team B's `--vct-team-a-*` / `--vct-team-b-*` properties.
 *
 * The returned style belongs on the element that also carries
 * `TEAM_SCOPE_CLASS` (`vct-team-scope`), so the resolved
 * `--vct-team-a`/`--vct-team-b` properties are declared on the same
 * element as their `-light`/`-dark` inputs (see `tokens.css` section 3b).
 *
 * @param teamA - The record's team A (its own `color`, possibly null).
 * @param teamB - The record's team B (its own `color`, possibly null).
 * @returns A React `CSSProperties` object with exactly four custom
 *   properties: `--vct-team-a-light`, `--vct-team-a-dark`,
 *   `--vct-team-b-light`, `--vct-team-b-dark`.
 * @throws Nothing.
 */
export function teamScopeStyle(teamA: Team, teamB: Team): CSSProperties {
  const merged: CustomPropertyMap = {
    ...rawTeamColorVars("vct-team-a", teamA.color),
    ...rawTeamColorVars("vct-team-b", teamB.color),
  };
  return merged as unknown as CSSProperties;
}
