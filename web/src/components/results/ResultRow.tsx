/*
 * ResultRow.tsx — one row of the P34 home Results list.
 *
 * Mirrors FixtureRow's flat bordered-row shape (not a card) and A/B
 * position channel. The only interactive element is the team-line link to
 * `/match/<id>/`; the result, forecast kind and verdict are plain text so a
 * row can be scanned without confusing which part is clickable.
 */

import Link from "next/link";
import type { JSX } from "react";

import { FixtureTimestamp } from "@/components/fixtures";
import type { CompletedFixture, Forecast } from "@/data/loadArtifact";
import { matchHref } from "@/routes";

import { ForecastKindBadge } from "./ForecastKindBadge";
import { formatPercent, formatSeriesScore } from "./resultFormat";

/**
 * Renders the "Model: {favourite} {pct}" text for a row.
 *
 * At an exact 0.5 series probability the line reads "Model: even (50%)"
 * (D7); otherwise it names the favoured team with its probability.
 *
 * @param result - The completed match whose team names to use.
 * @param forecast - The match's frozen forecast.
 * @returns The model favourite sentence for the row.
 * @throws Nothing.
 */
function modelFavouriteLine(
  result: CompletedFixture,
  forecast: Forecast,
): string {
  const p = forecast.overall.p_a_wins_series;
  if (!Number.isFinite(p) || p === 0.5) {
    return "Model: even (50%)";
  }
  const favouriteName =
    p > 0.5 ? result.team_a.name : result.team_b.name;
  const favouriteProbability = p > 0.5 ? p : 1 - p;
  return `Model: ${favouriteName} ${formatPercent(favouriteProbability)}`;
}

/** Props of one result list row (see component doc). */
export interface ResultRowProps {
  /** The completed match record to render. */
  result: CompletedFixture;
}

/**
 * Renders one completed match as a result-list row.
 *
 * @param props.result - The completed match record to render.
 * @returns An `<li>` (inside `ResultsList`'s `<ul>`) with the team line
 *   link, best-of and timestamp, the final series score and winner, and
 *   either "No forecast" or the forecast kind badge, model favourite line
 *   and correctness verdict.
 * @throws Nothing — the formatting helpers used here are total for valid
 *   wire records.
 */
export function ResultRow({ result }: ResultRowProps): JSX.Element {
  const winner = result.result.winner;
  const winnerText =
    winner === "a"
      ? `${result.team_a.name} won`
      : winner === "b"
        ? `${result.team_b.name} won`
        : "drawn";
  const forecast = result.forecast;
  const verdict = result.comparison?.correct_winner ?? null;

  return (
    <li className="flex flex-col gap-2 border-b border-border py-4 sm:flex-row sm:items-start sm:justify-between sm:gap-6">
      <div className="flex flex-col gap-1">
        <Link
          href={matchHref(result.match_id)}
          className="flex flex-wrap items-baseline gap-x-2 text-base font-medium"
        >
          <span className="vct-side-a">{result.team_a.name}</span>
          <span className="text-sm font-normal text-muted">vs</span>
          <span className="vct-side-b">{result.team_b.name}</span>
        </Link>
        <p className="text-sm text-muted">
          {result.best_of} ·{" "}
          <FixtureTimestamp scheduledAt={result.scheduled_at} />
        </p>
      </div>
      <div className="flex flex-col gap-1 sm:items-end">
        <p className="text-sm">
          <span className="font-medium">
            Final {formatSeriesScore(result.result.series_score)}
          </span>{" "}
          · {winnerText}
        </p>
        {forecast === null ? (
          <p className="text-sm text-muted">No forecast</p>
        ) : (
          <p className="flex flex-wrap items-baseline gap-x-2 text-sm">
            <ForecastKindBadge kind={forecast.forecast_kind} />
            <span>{modelFavouriteLine(result, forecast)}</span>
            {verdict === true ? (
              <span data-verdict>
                <span aria-hidden="true">✓</span> Correct
              </span>
            ) : verdict === false ? (
              <span data-verdict>
                <span aria-hidden="true">✗</span> Wrong
              </span>
            ) : null}
          </p>
        )}
      </div>
    </li>
  );
}
