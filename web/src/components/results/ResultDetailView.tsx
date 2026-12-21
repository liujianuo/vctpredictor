/*
 * ResultDetailView.tsx — the P34 prediction-vs-result comparison view.
 *
 * Renders the blocks for one completed match in this fixed order:
 * Result → (Forecast, when no forecast exists, which stops the forecast
 * blocks) → Prediction vs result → Series score → Veto → Maps → a link to
 * the methodology's past-forecasts section.
 *
 * Every derived value comes from the wire (`result`, `forecast`,
 * `comparison`); nothing is recomputed here except display formatting.
 * The predicted veto rows come from `comparison.veto_aligned_actions`,
 * already stage-aligned in Python (P35), and `comparison.veto_reference`
 * only selects the intro text and top-veto probability (D5). The component
 * throws on a malformed record so a bad artifact fails the static-export
 * build rather than rendering a misleading page.
 *
 * The root carries the `.vct-team-scope` class and the record's per-team
 * colour custom properties, so every `TeamMark`/`SideSwatch` and four-way
 * bar inside picks up this record's own colours (never a global lookup).
 */

import Link from "next/link";
import type { JSX } from "react";

import { SideSwatch, TeamMark, TEAM_SCOPE_CLASS, teamScopeStyle } from "@/components/team";
import { DataBackingBadge } from "@/components/fixtures";
import type { CompletedFixture } from "@/data/loadArtifact";
import { PAST_FORECASTS_HREF } from "@/routes";

import {
  FourWayDistributionBar,
  ScorelineDistributionBar,
} from "../charts";
import {
  formatPercent,
  formatSeriesScore,
  formatUtc,
  noForecastText,
  priorMapsLabel,
  toFourWayTuple,
  vetoStepText,
} from "./resultFormat";

/** Props of the internal section-heading helper. */
interface SectionHeadingProps {
  /** The heading element's fixed id (also the section's aria-labelledby). */
  id: string;
  /** The visible heading text. */
  label: string;
  /** Whether to render an `<h2>` (true) or a bold `<p>` (false). */
  headings: boolean;
}

/**
 * Renders one block label as an `<h2>` or a bold `<p>`.
 *
 * @param props.id - The fixed heading id used by `aria-labelledby`.
 * @param props.label - The visible label text.
 * @param props.headings - When true render `<h2>`, otherwise `<p>`.
 * @returns The heading element carrying `id`.
 * @throws Nothing.
 */
function SectionHeading({
  id,
  label,
  headings,
}: SectionHeadingProps): JSX.Element {
  if (headings) {
    return (
      <h2 id={id} className="text-base font-semibold">
        {label}
      </h2>
    );
  }
  return (
    <p id={id} className="font-semibold">
      {label}
    </p>
  );
}

/**
 * Renders the actual map outcome label for one `outcome_index`.
 *
 * @param outcomeIndex - The wire `outcome_index` (0..3).
 * @param teamAName - Team A's display name.
 * @param teamBName - Team B's display name.
 * @returns `"{A} in regulation"`, `"{A} in overtime"`, `"{B} in overtime"`
 *   or `"{B} in regulation"` for indices 0, 1, 2 and 3 respectively.
 * @throws Error — when `outcomeIndex` is outside 0..3.
 */
function mapOutcomeLabel(
  outcomeIndex: number,
  teamAName: string,
  teamBName: string,
): string {
  switch (outcomeIndex) {
    case 0:
      return `${teamAName} in regulation`;
    case 1:
      return `${teamAName} in overtime`;
    case 2:
      return `${teamBName} in overtime`;
    case 3:
      return `${teamBName} in regulation`;
    default:
      throw new Error(
        `ResultDetailView: unknown outcome_index ${outcomeIndex}`,
      );
  }
}

/** Props of the prediction-vs-result detail view (see component doc). */
export interface ResultDetailViewProps {
  /** The completed match record to render. */
  result: CompletedFixture;
  /** When true, block labels are `<h2>` (the page passes this). */
  headings?: boolean;
  /**
   * `artifact.display_levels.data_backing.limited_below_maps`, used only
   * to name the threshold in the full data-backing description.
   */
  limitedBelowMaps?: number;
}

/**
 * Renders the prediction-vs-result blocks for one completed match.
 *
 * @param props.result - The completed match record to render.
 * @param props.headings - When true, render each block label as `<h2>`
 *   (default false renders a bold `<p>`).
 * @param props.limitedBelowMaps - Optional shipped data-backing threshold
 *   passed to the full badge description.
 * @returns A `<div>` stacking the Result block, the Forecast block (when
 *   there is no forecast) or the Prediction / Series score / Veto / Maps
 *   blocks, and the past-forecasts methodology link.
 * @throws Error — when `result.forecast` is non-null but
 *   `result.comparison` is null; when `comparison.maps.length` differs
 *   from `result.maps.length`; when a comparison map has probabilities but
 *   a null companion field; or propagated from a formatting helper
 *   (`toFourWayTuple`, `vetoStepText`, `noForecastText`, `formatUtc`,
 *   `mapOutcomeLabel`).
 */
export function ResultDetailView({
  result,
  headings = false,
  limitedBelowMaps,
}: ResultDetailViewProps): JSX.Element {
  const actual = result.result;
  const forecast = result.forecast;
  const comparison = result.comparison;

  if (forecast !== null && comparison === null) {
    throw new Error(
      `ResultDetailView: match ${result.match_id} has a forecast but no comparison`,
    );
  }
  if (
    comparison !== null &&
    comparison.maps.length !== actual.maps.length
  ) {
    throw new Error(
      `ResultDetailView: match ${result.match_id} comparison.maps (${comparison.maps.length}) and result.maps (${actual.maps.length}) are not parallel`,
    );
  }

  const winnerName =
    actual.winner === "a"
      ? result.team_a.name
      : actual.winner === "b"
        ? result.team_b.name
        : null;

  return (
    <div
      className={`${TEAM_SCOPE_CLASS} flex flex-col gap-8`}
      style={teamScopeStyle(result.team_a, result.team_b)}
    >
      <section aria-labelledby="result-score">
        <SectionHeading
          id="result-score"
          label="Result"
          headings={headings}
        />
        <p className="flex flex-wrap items-baseline gap-x-3 text-lg">
          <TeamMark team={result.team_a} />{" "}
          <span className="font-medium">
            {formatSeriesScore(actual.series_score)}
          </span>{" "}
          <TeamMark team={result.team_b} />
        </p>
        <p>
          {winnerName === null
            ? "The series was drawn."
            : `${winnerName} won the series.`}
        </p>
        {!actual.maps_complete ? (
          <p>
            {"Map-by-map scores are incomplete for this match (for " +
              "example a forfeit)."}
          </p>
        ) : null}
      </section>

      {forecast === null ? (
        <section aria-labelledby="result-no-forecast">
          <SectionHeading
            id="result-no-forecast"
            label="Forecast"
            headings={headings}
          />
          <p>{noForecastText(result.no_forecast_reason)}</p>
        </section>
      ) : comparison === null ? null : (
        <>
          <PredictionBlock
            result={result}
            forecast={forecast}
            comparison={comparison}
            headings={headings}
            limitedBelowMaps={limitedBelowMaps}
          />
          <section aria-labelledby="result-series">
            <SectionHeading
              id="result-series"
              label="Series score"
              headings={headings}
            />
            <ScorelineDistributionBar
              probabilities={forecast.overall.series_probabilities}
              labels={result.scoreline_labels}
              highlightIndex={comparison.actual_score_index}
            />
            <SeriesScoreSentences
              result={result}
              forecast={forecast}
              comparison={comparison}
            />
          </section>
          <VetoBlock
            result={result}
            forecast={forecast}
            comparison={comparison}
            headings={headings}
          />
          <MapsBlock
            result={result}
            forecast={forecast}
            comparison={comparison}
            headings={headings}
          />
        </>
      )}

      <p className="text-sm text-muted">
        <Link href={PAST_FORECASTS_HREF} className="hover:underline">
          How past forecasts were made
        </Link>
      </p>
    </div>
  );
}

/** Props of the internal prediction-vs-result block. */
interface PredictionBlockProps {
  /** The completed match record. */
  result: CompletedFixture;
  /** The non-null frozen forecast. */
  forecast: NonNullable<CompletedFixture["forecast"]>;
  /** The non-null comparison. */
  comparison: NonNullable<CompletedFixture["comparison"]>;
  /** Whether block labels are `<h2>` (true) or bold `<p>` (false). */
  headings: boolean;
  /** Optional shipped data-backing threshold for the badge description. */
  limitedBelowMaps?: number;
}

/**
 * Renders the "Prediction vs result" block.
 *
 * @param props.result - The completed match record.
 * @param props.forecast - The frozen forecast block.
 * @param props.comparison - The comparison block.
 * @param props.headings - Whether the block label is an `<h2>`.
 * @param props.limitedBelowMaps - Optional data-backing threshold for the
 *   badge description.
 * @returns The prediction-vs-result `<section>`.
 * @throws Error — propagated from `formatUtc` when a timestamp is invalid.
 */
function PredictionBlock({
  result,
  forecast,
  comparison,
  headings,
  limitedBelowMaps,
}: PredictionBlockProps): JSX.Element {
  const pASeries = forecast.overall.p_a_wins_series;
  const favouriteSentence =
    pASeries === 0.5
      ? "Before the match, the model rated this an even match."
      : `Before the match, the model favoured ${
          pASeries > 0.5 ? result.team_a.name : result.team_b.name
        } at ${formatPercent(
          Math.max(pASeries, 1 - pASeries),
        )} to win the series.`;
  const cutoffUtc = formatUtc(forecast.cutoff);
  const provenance =
    `Forecast made ${formatUtc(forecast.logged_at)} · data cutoff ` +
    `${cutoffUtc} · model ${forecast.model_version}` +
    ` — trained only on matches before ${cutoffUtc.slice(0, 10)}`;

  return (
    <section aria-labelledby="result-prediction">
      <SectionHeading
        id="result-prediction"
        label="Prediction vs result"
        headings={headings}
      />
      <p>
        {favouriteSentence}
        {comparison.correct_winner === true ? (
          <>
            {" "}
            <span aria-hidden="true">✓</span> Correct.
          </>
        ) : comparison.correct_winner === false ? (
          <>
            {" "}
            <span aria-hidden="true">✗</span> Wrong.
          </>
        ) : null}
      </p>
      <p className="text-sm text-muted">{provenance}</p>
      {forecast.data_backing !== null ? (
        <DataBackingBadge
          backing={forecast.data_backing}
          teamAName={result.team_a.name}
          teamBName={result.team_b.name}
          variant="full"
          limitedBelowMaps={limitedBelowMaps}
        />
      ) : null}
      <p className="text-sm">Pre-match summary: {forecast.narrative}</p>
    </section>
  );
}

/** Props of the internal series-score sentence row. */
interface SeriesScoreSentencesProps {
  /** The completed match record. */
  result: CompletedFixture;
  /** The non-null frozen forecast. */
  forecast: NonNullable<CompletedFixture["forecast"]>;
  /** The non-null comparison. */
  comparison: NonNullable<CompletedFixture["comparison"]>;
}

/**
 * Renders the actual-score and most-likely-score sentences beneath the
 * scoreline chart.
 *
 * @param props.result - The completed match record.
 * @param props.forecast - The frozen forecast block.
 * @param props.comparison - The comparison block.
 * @returns A fragment of two `<p>` sentences.
 * @throws Error — when `actual_score_index` is non-null but
 *   `p_actual_series_score` is null.
 */
function SeriesScoreSentences({
  result,
  forecast,
  comparison,
}: SeriesScoreSentencesProps): JSX.Element {
  let actualSentence: string;
  if (comparison.actual_score_index === null) {
    actualSentence =
      `The actual score ${formatSeriesScore(
        result.result.series_score,
      )} is not a possible best-of-${result.best_of_int} scoreline, so ` +
      "it cannot be marked.";
  } else {
    if (comparison.p_actual_series_score === null) {
      throw new Error(
        `ResultDetailView: match ${result.match_id} has an actual_score_index but no p_actual_series_score`,
      );
    }
    actualSentence =
      `Actual score ${
        result.scoreline_labels[comparison.actual_score_index]
      }: the model gave it ${formatPercent(
        comparison.p_actual_series_score,
      )}.`;
  }
  const predictedIndex = comparison.predicted_score_index;
  const matchSuffix =
    comparison.series_score_correct === true
      ? " — ✓ matched."
      : comparison.series_score_correct === false
        ? " — ✗ missed."
        : "";
  const mostLikelySentence =
    `Most likely score: ${result.scoreline_labels[predictedIndex]} ` +
    `(${formatPercent(
      forecast.overall.series_probabilities[predictedIndex],
    )})${matchSuffix}`;

  return (
    <>
      <p>{actualSentence}</p>
      <p>{mostLikelySentence}</p>
    </>
  );
}

/** Props of the internal veto block. */
interface VetoBlockProps {
  /** The completed match record. */
  result: CompletedFixture;
  /** The non-null frozen forecast. */
  forecast: NonNullable<CompletedFixture["forecast"]>;
  /** The non-null comparison. */
  comparison: NonNullable<CompletedFixture["comparison"]>;
  /** Whether the block label is an `<h2>`. */
  headings: boolean;
}

/**
 * Renders the "Veto" block: predicted-vs-actual step table with matches
 * marked.
 *
 * @param props.result - The completed match record.
 * @param props.forecast - The frozen forecast block.
 * @param props.comparison - The comparison block.
 * @param props.headings - Whether the block label is an `<h2>`.
 * @returns The veto `<section>`; when the result has no recorded veto it
 *   contains only the not-recorded sentence.
 * @throws Error — when `veto_reference` is `"top_veto"` but
 *   `forecast.top_vetos` is empty, when a recorded veto has no
 *   `veto_aligned_actions`, or propagated from `vetoStepText` and
 *   `formatPercent`.
 */
function VetoBlock({
  result,
  forecast,
  comparison,
  headings,
}: VetoBlockProps): JSX.Element {
  const actualVeto = result.result.veto;
  if (actualVeto === null) {
    return (
      <section aria-labelledby="result-veto">
        <SectionHeading
          id="result-veto"
          label="Veto"
          headings={headings}
        />
        <p>The actual veto was not recorded for this match.</p>
      </section>
    );
  }

  let intro: string;
  if (comparison.veto_reference === "top_veto") {
    const top = forecast.top_vetos[0];
    if (top === undefined) {
      throw new Error(
        `ResultDetailView: match ${result.match_id} has veto_reference "top_veto" but no top_vetos`,
      );
    }
    intro =
      "Predicted: the model's single most likely veto (" +
      `${formatPercent(
        top.veto_probability,
      )} of all sequences). Exact vetos are rarely predicted in full, ` +
      "so the useful signal is how many steps matched.";
  } else {
    intro = "Predicted: the model's step-by-step most likely veto.";
  }
  const predictedActions = comparison.veto_aligned_actions;
  if (predictedActions === null) {
    throw new Error(
      `ResultDetailView: match ${result.match_id} has a veto but no veto_aligned_actions`,
    );
  }
  const swapped = comparison.veto_step_swapped;
  const anySwapped = swapped?.some(Boolean) ?? false;

  let summary =
    `${comparison.veto_steps_matched} of ${actualVeto.length} steps ` +
    "matched.";
  if (comparison.actual_veto_rank !== null) {
    summary +=
      ` The actual veto was the model's #${comparison.actual_veto_rank} ` +
      "most likely sequence.";
  } else if (forecast.top_vetos.length > 0) {
    summary +=
      " The actual veto was not among the model's " +
      `${forecast.top_vetos.length} most likely sequences.`;
  }

  const stepCount = Math.max(actualVeto.length, predictedActions.length);
  const stepMatches = comparison.veto_step_matches;

  return (
    <section aria-labelledby="result-veto">
      <SectionHeading id="result-veto" label="Veto" headings={headings} />
      <p className="text-sm text-muted">{intro}</p>
      {anySwapped ? (
        <p className="text-sm text-muted" data-veto-aligned-note="true">
          {"Teams act in pairs (both ban, then both pick, and so on). " +
            "Where the model had the two teams of a pair in the other " +
            "order, its two steps are swapped so each row lines up " +
            "with the team that actually acted."}
        </p>
      ) : null}
      <p>{summary}</p>
      <ol className="flex flex-col">
        {Array.from({ length: stepCount }, (_, i) => {
          const flag = stepMatches?.[i] ?? false;
          const predictedAction =
            i < predictedActions.length ? predictedActions[i] : undefined;
          const actualAction = i < actualVeto.length ? actualVeto[i] : undefined;
          const predictedSide = vetoSwatchSide(predictedAction?.team, result);
          const actualSide = vetoSwatchSide(actualAction?.team, result);
          return (
            <li
              key={i}
              data-step-match={flag ? "true" : "false"}
              data-step-swapped={swapped?.[i] ? "true" : "false"}
              className="grid grid-cols-1 gap-x-4 border-b border-border py-2 text-sm sm:grid-cols-[3rem_1fr_1fr_6rem]"
            >
              <span className="text-muted">Step {i + 1}</span>
              <span>
                <span className="text-muted">Predicted: </span>
                {predictedAction !== undefined ? (
                  <>
                    {predictedSide === null ? null : (
                      <SideSwatch side={predictedSide} />
                    )}
                    {vetoStepText(predictedAction)}
                    {swapped?.[i] ? (
                      <span className="text-xs text-muted">
                        {" (reordered within stage)"}
                      </span>
                    ) : null}
                  </>
                ) : (
                  "—"
                )}
              </span>
              <span>
                <span className="text-muted">Actual: </span>
                {actualAction !== undefined ? (
                  <>
                    {actualSide === null ? null : (
                      <SideSwatch side={actualSide} />
                    )}
                    {vetoStepText(actualAction)}
                  </>
                ) : (
                  "—"
                )}
              </span>
              <span>
                {flag ? (
                  <>
                    <span aria-hidden="true">✓</span> Match
                  </>
                ) : (
                  <>
                    <span aria-hidden="true">✗</span> Different
                  </>
                )}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/**
 * Returns the side ("a" or "b") that acted in a veto step, for the
 * decorative side swatch, or null when the step is unresolved or the id
 * matches neither team of this record.
 *
 * @param teamId - The step's acting team id (`VetoAction.team` /
 *   `ResultVetoAction.team`), possibly null on a decider/unresolved step.
 * @param result - The completed match record carrying `team_a.id` /
 *   `team_b.id`.
 * @returns `"a"` when `teamId` equals team A's id, `"b"` when it equals
 *   team B's id, otherwise null.
 * @throws Nothing.
 */
function vetoSwatchSide(
  teamId: string | null | undefined,
  result: CompletedFixture,
): "a" | "b" | null {
  if (teamId === undefined || teamId === null) {
    return null;
  }
  if (teamId === result.team_a.id) {
    return "a";
  }
  if (teamId === result.team_b.id) {
    return "b";
  }
  return null;
}

/** Props of the internal maps block. */
interface MapsBlockProps {
  /** The completed match record. */
  result: CompletedFixture;
  /** The non-null frozen forecast. */
  forecast: NonNullable<CompletedFixture["forecast"]>;
  /** The non-null comparison. */
  comparison: NonNullable<CompletedFixture["comparison"]>;
  /** Whether the block label is an `<h2>`. */
  headings: boolean;
}

/**
 * Renders the "Maps" block: per-map predicted distribution versus actual
 * outcome.
 *
 * @param props.result - The completed match record.
 * @param props.forecast - The frozen forecast block.
 * @param props.comparison - The comparison block.
 * @param props.headings - Whether the block label is an `<h2>`.
 * @returns The maps `<section>`.
 * @throws Error — when a priced comparison map has null companion fields
 *   (`n_games_backing`, `p_a_wins_map` or `p_actual_outcome`), propagated
 *   from `toFourWayTuple` / `formatPercent`, or from `mapOutcomeLabel` for
 *   an unknown `outcome_index`.
 */
function MapsBlock({
  result,
  forecast,
  comparison,
  headings,
}: MapsBlockProps): JSX.Element {
  const summary =
    comparison.n_maps_compared === 0
      ? "The model priced none of the maps that were played."
      : "The model picked the map winner on " +
        `${comparison.n_map_winners_correct} of ` +
        `${comparison.n_maps_compared} maps it priced.`;

  return (
    <section aria-labelledby="result-maps">
      <SectionHeading id="result-maps" label="Maps" headings={headings} />
      <p>{summary}</p>
      <ul className="flex flex-col">
        {result.result.maps.map((actualMap, i) => {
          const mapComparison = comparison.maps[i];
          const probabilities = mapComparison.probabilities;
          const mapTitle =
            `Map ${actualMap.map_index + 1} · ${actualMap.map_name} — ` +
            `${result.team_a.name} ${actualMap.a_score}–` +
            `${actualMap.b_score} ${result.team_b.name}` +
            (actualMap.overtime ? " · overtime" : "");
          const unpricedNote =
            "The model did not price this map: it was not in any of its " +
            `${forecast.top_vetos.length} most likely vetos.`;
          return (
            <li key={actualMap.map_index} data-map-index={actualMap.map_index}>
              <p className="text-sm font-medium">{mapTitle}</p>
              {probabilities !== null ? (
                <PricedMapDetail
                  result={result}
                  mapComparison={mapComparison}
                  actualMap={actualMap}
                  probabilities={probabilities}
                />
              ) : (
                <p className="text-sm text-muted" data-map-unpriced>
                  {unpricedNote}
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** Props of the internal priced-map detail. */
interface PricedMapDetailProps {
  /** The completed match record. */
  result: CompletedFixture;
  /** The map's non-null comparison row. */
  mapComparison: NonNullable<CompletedFixture["comparison"]>["maps"][number];
  /** The matching actual map row. */
  actualMap: CompletedFixture["result"]["maps"][number];
  /** The map's four-way probability vector. */
  probabilities: number[];
}

/**
 * Renders the forecast, bar, verdict and provenance note for one priced
 * map.
 *
 * @param props.result - The completed match record.
 * @param props.mapComparison - The map's comparison row.
 * @param props.actualMap - The matching actual map row.
 * @param props.probabilities - The map's non-null probability vector.
 * @returns A fragment with the forecast sentence, four-way bar, verdict
 *   sentence and, for a top-veto-sourced map, the provenance note.
 * @throws Error — when a companion comparison field is null, or
 *   propagated from `toFourWayTuple` / `formatPercent` / `mapOutcomeLabel`.
 */
function PricedMapDetail({
  result,
  mapComparison,
  actualMap,
  probabilities,
}: PricedMapDetailProps): JSX.Element {
  const nGamesBacking = mapComparison.n_games_backing;
  const pAWinsMap = mapComparison.p_a_wins_map;
  const pActualOutcome = mapComparison.p_actual_outcome;
  if (
    nGamesBacking === null ||
    pAWinsMap === null ||
    pActualOutcome === null
  ) {
    throw new Error(
      `ResultDetailView: match ${result.match_id} map ${actualMap.map_index} has probabilities but a null companion field`,
    );
  }
  const teamA = result.team_a.name;
  const teamB = result.team_b.name;
  const forecastSentence =
    `Forecast from ${priorMapsLabel(nGamesBacking)}: ${teamA} ` +
    `${formatPercent(pAWinsMap)} to win this map. The actual outcome (` +
    `${mapOutcomeLabel(
      actualMap.outcome_index,
      teamA,
      teamB,
    )}) had ${formatPercent(pActualOutcome)}.`;
  const topVetoNote =
    "This map was not in the model's step-by-step most likely veto; " +
    "its forecast comes from the highest-ranked veto that included it.";
  return (
    <>
      <p className="text-sm text-muted">{forecastSentence}</p>
      <FourWayDistributionBar
        probabilities={toFourWayTuple(probabilities)}
        teamALabel={teamA}
        teamBLabel={teamB}
      />
      <p data-map-verdict>
        {mapComparison.map_winner_correct === true ? (
          <>
            <span aria-hidden="true">✓</span> Favourite won the map
          </>
        ) : mapComparison.map_winner_correct === false ? (
          <>
            <span aria-hidden="true">✗</span> Upset
          </>
        ) : (
          "Even forecast — no favourite"
        )}
      </p>
      {mapComparison.forecast_source === "top_veto" ? (
        <p className="text-xs text-muted">{topVetoNote}</p>
      ) : null}
    </>
  );
}
