/*
 * resultFormat.ts — pure formatting and selection helpers for the P34
 * results view.
 *
 * These helpers are deliberately local to `components/results/` (D11):
 * `match-detail` owns its own sibling helpers (and `fixtures` owns its
 * `formatPercent`), so the results subtree copies the small rules it needs
 * rather than introducing sideways feature-tree imports. Everything here is
 * a pure transformation of wire values except the documented malformed-input
 * throws.
 */

import { formatUtcDateTime, parseNaiveUtc } from "@/time";

/**
 * Formats a probability as a whole-percent string (D8).
 *
 * Probabilities strictly between 0 and 0.01 render as `"<1%"` rather than
 * `"0%"` so a small but non-zero chance is never shown as impossible.
 *
 * @param p - A probability in [0, 1].
 * @returns `"<1%"` when `0 < p < 0.01`, otherwise
 *   `${Math.round(p * 100)}%`.
 * @throws Nothing — any numeric input formats.
 */
export function formatPercent(p: number): string {
  if (p > 0 && p < 0.01) {
    return "<1%";
  }
  return `${Math.round(p * 100)}%`;
}

/**
 * Narrows a wire probability vector to the length-4 tuple
 * `FourWayDistributionBar` requires (D11 copy of the match-detail rule).
 *
 * @param values - A wire vector of four outcome probabilities.
 * @returns The same four values as a fixed-length tuple.
 * @throws Error — when `values.length` is not exactly 4.
 */
export function toFourWayTuple(
  values: number[],
): [number, number, number, number] {
  if (values.length !== 4) {
    throw new Error(
      `FourWayDistributionBar requires exactly 4 values per outcome vector, got ${values.length}`,
    );
  }
  return [values[0], values[1], values[2], values[3]];
}

/**
 * Renders a prior-map backing count, pluralising correctly.
 *
 * @param n - The `n_games_backing` count (a non-negative integer).
 * @returns `"1 prior map"` when `n === 1`, otherwise `"N prior maps"`.
 * @throws Nothing.
 */
export function priorMapsLabel(n: number): string {
  return `${n} prior ${n === 1 ? "map" : "maps"}`;
}

/**
 * Formats a two-entry series score with an en dash, e.g. `"2–1"`.
 *
 * @param score - The `[a_wins, b_wins]` series score.
 * @returns `${score[0]}–${score[1]}`.
 * @throws Nothing.
 */
export function formatSeriesScore(score: number[]): string {
  return `${score[0]}–${score[1]}`;
}

/**
 * Formats a naive UTC wire timestamp with a trailing `" UTC"` label.
 *
 * @param iso - An ISO-8601 wire timestamp (naive strings read as UTC).
 * @returns `formatUtcDateTime(parseNaiveUtc(iso))` plus `" UTC"`, e.g.
 *   `"2026-08-30 12:00 UTC"`.
 * @throws Error — when `parseNaiveUtc` returns null (unparseable input).
 */
export function formatUtc(iso: string): string {
  const instant = parseNaiveUtc(iso);
  if (instant === null) {
    throw new Error(`resultFormat: unparseable UTC timestamp "${iso}"`);
  }
  return `${formatUtcDateTime(instant)} UTC`;
}

/** The veto-step fields `vetoStepText` reads. */
export interface VetoStepLike {
  /** `"ban"`, `"pick"` or `"decider"`. */
  action: string;
  /** The acted-on map's name. */
  map_name: string;
  /** Resolved team display name, or null when unresolved/decider. */
  team_name: string | null;
  /** Raw abbreviation, or null/undefined when absent. */
  team_tag?: string | null;
}

/**
 * Renders one veto step in plain English.
 *
 * @param step - The veto action, map and acting team fields.
 * @returns `"{who} bans {map}"` for ban, `"{who} picks {map}"` for pick,
 *   and `"{map} is the decider"` for decider, where
 *   `who = team_name ?? team_tag ?? "Unknown team"`.
 * @throws Error — when `step.action` is not ban, pick or decider.
 */
export function vetoStepText(step: VetoStepLike): string {
  const who = step.team_name ?? step.team_tag ?? "Unknown team";
  if (step.action === "ban") {
    return `${who} bans ${step.map_name}`;
  }
  if (step.action === "pick") {
    return `${who} picks ${step.map_name}`;
  }
  if (step.action === "decider") {
    return `${step.map_name} is the decider`;
  }
  throw new Error(`resultFormat: unknown veto action "${step.action}"`);
}

/**
 * Maps a no-forecast reason code to the fixed user-facing copy (D13).
 *
 * @param reason - The wire `no_forecast_reason` value (or null).
 * @returns The fixed explanatory sentence for that reason code.
 * @throws Error — for any reason outside the five contract codes,
 *   including null.
 */
export function noForecastText(reason: string | null): string {
  switch (reason) {
    case "no_logged_forecast":
      return "No forecast was logged for this match.";
    case "no_pre_match_forecast":
      return (
        "No forecast was logged before this match started, so none is shown."
      );
    case "forecast_teams_mismatch":
      return (
        "The logged forecast was for a different pair of teams, so it is " +
        "not shown."
      );
    case "forecast_best_of_mismatch":
      return (
        "The logged forecast assumed a different series length, so it is " +
        "not shown."
      );
    case "forecast_invalid":
      return "The logged forecast failed validation, so it is not shown.";
    default:
      throw new Error(
        `resultFormat: unknown no_forecast_reason "${String(reason)}"`,
      );
  }
}
