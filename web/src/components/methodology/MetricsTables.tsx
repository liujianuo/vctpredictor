/*
 * MetricsTables.tsx — the three held-out evaluation tables plus the
 * provenance line (P21b, D3).
 *
 * All values are rendered verbatim from the narrowed summary, formatted
 * only (toFixed(4) for proper scores/cross-entropy, whole percent for
 * accuracies). No delta or derived number is computed here — Python owns
 * derivation (AGENTS).
 */

import type { JSX } from "react";

import { formatUtcDateTime, parseNaiveUtc } from "@/time";

import type { MetricsSummaryV1 } from "./metricsSummary";

/** Formats a proper score or cross-entropy with four decimals. */
function fmtScore(value: number): string {
  return value.toFixed(4);
}

/** Formats an accuracy in [0, 1] as a whole percent. */
function fmtAccuracy(value: number): string {
  return `${Math.round(value * 100)}%`;
}

/**
 * Formats a `summarized_at` ISO string as a UTC date-time.
 *
 * @param value - The ISO string.
 * @returns The `YYYY-MM-DD HH:MM` UTC rendering, or the raw string when
 *   unparseable.
 * @throws Nothing.
 */
function fmtSummarizedAt(value: string): string {
  const parsed = parseNaiveUtc(value);
  return parsed === null ? value : formatUtcDateTime(parsed);
}

/** Props of the metrics tables (see component doc). */
export interface MetricsTablesProps {
  /** The narrowed v1 summary to render. */
  summary: MetricsSummaryV1;
  /** `artifact.model_version`, for the provenance mismatch note. */
  artifactModelVersion: string;
}

/**
 * Renders the three metrics tables and the provenance line.
 *
 * The tables fit the column at phone widths: no minimum width is forced
 * on them, so at 390px they shrink to the available width and their
 * captions wrap. Each table still sits in a horizontally scrollable,
 * keyboard-reachable `role="region"` wrapper (the MapLeveragePanel
 * pattern), which only scrolls when the viewport is narrower than the
 * table's min-content width (below 320px).
 *
 * @param props.summary - The narrowed summary.
 * @param props.artifactModelVersion - The artifact's model version.
 * @returns Three `<table>`s with `data-metrics-table` hooks inside
 *   scrollable regions, then the provenance block: when
 *   `summary.map_model_form` is present, one
 *   paragraph describing the model-form design (D5, replacing both the
 *   dataset/model provenance line and the mismatch note); otherwise the
 *   v1 provenance paragraph and, when the model versions differ (and
 *   neither is "unstamped"), a muted mismatch note.
 * @throws Nothing — every value is already narrowed to a finite number.
 */
export function MetricsTables({
  summary,
  artifactModelVersion,
}: MetricsTablesProps): JSX.Element {
  const showMismatch =
    summary.model_version !== artifactModelVersion &&
    summary.model_version !== "unstamped" &&
    artifactModelVersion !== "unstamped";

  return (
    <div className="flex flex-col gap-6">
      <div
        role="region"
        aria-label="Per-map evaluation table"
        tabIndex={0}
        className="min-w-0 overflow-x-auto"
      >
        <table
          data-metrics-table="per-map"
          className="w-full border-collapse text-sm"
        >
        <caption className="text-left text-xs text-muted">
          Per-map, four-way outcome — {summary.per_map.n_eval} held-out maps.
        </caption>
        <thead>
          <tr>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Metric
            </th>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Deployed model
            </th>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Four-way baseline
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Ranked probability score (lower is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.per_map.model.mean_rps)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.per_map.baseline.mean_rps)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Log loss (lower is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.per_map.model.mean_log_loss)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.per_map.baseline.mean_log_loss)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Marginal accuracy (higher is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.per_map.model.marginal_binary_accuracy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.per_map.baseline.marginal_binary_accuracy)}
            </td>
          </tr>
        </tbody>
        </table>
      </div>

      <div
        role="region"
        aria-label="Series evaluation table"
        tabIndex={0}
        className="min-w-0 overflow-x-auto"
      >
        <table
          data-metrics-table="series"
          className="w-full border-collapse text-sm"
        >
        <caption className="text-left text-xs text-muted">
          Series (Bo3) — {summary.series.n_eval} held-out series,{" "}
          {summary.series.n_samples} sampled vetos per series, seed{" "}
          {summary.series.seed}.
        </caption>
        <thead>
          <tr>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Metric
            </th>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Two-stage pipeline
            </th>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Flat scoreline baseline
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Ranked probability score (lower is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.series.two_stage.mean_rps)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.series.flat_baseline.mean_rps)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Log loss (lower is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.series.two_stage.mean_log_loss)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.series.flat_baseline.mean_log_loss)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Marginal accuracy (higher is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.series.two_stage.marginal_binary_accuracy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {
                fmtAccuracy(
                  summary.series.flat_baseline.marginal_binary_accuracy,
                )
              }
            </td>
          </tr>
        </tbody>
        </table>
      </div>

      <div
        role="region"
        aria-label="Veto evaluation table"
        tabIndex={0}
        className="min-w-0 overflow-x-auto"
      >
        <table
          data-metrics-table="veto"
          className="w-full border-collapse text-sm"
        >
        <caption className="text-left text-xs text-muted">
          Veto steps — ban {summary.veto.ban.n_steps} steps, pick{" "}
          {summary.veto.pick.n_steps} steps.
        </caption>
        <thead>
          <tr>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Metric
            </th>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Conditional logit
            </th>
            <th
              scope="col"
              className="pr-3 pb-1 text-left align-bottom font-medium"
            >
              Frequency baseline
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Ban cross-entropy (lower is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.veto.ban.model.mean_cross_entropy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.veto.ban.baseline.mean_cross_entropy)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Ban top-1 accuracy (higher is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.ban.model.top1_accuracy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.ban.baseline.top1_accuracy)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Ban top-3 accuracy (higher is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.ban.model.top3_accuracy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.ban.baseline.top3_accuracy)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Pick cross-entropy (lower is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.veto.pick.model.mean_cross_entropy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtScore(summary.veto.pick.baseline.mean_cross_entropy)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Pick top-1 accuracy (higher is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.pick.model.top1_accuracy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.pick.baseline.top1_accuracy)}
            </td>
          </tr>
          <tr>
            <th
              scope="row"
              className="py-1 pr-3 text-left align-top font-normal"
            >
              Pick top-3 accuracy (higher is better)
            </th>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.pick.model.top3_accuracy)}
            </td>
            <td className="py-1 pr-3 align-top">
              {fmtAccuracy(summary.veto.pick.baseline.top3_accuracy)}
            </td>
          </tr>
        </tbody>
        </table>
      </div>

      {summary.map_model_form !== undefined ? (
        <p className="text-sm text-muted">
          Computed on {fmtSummarizedAt(summary.summarized_at)} from matches
          held out from training: the most recent completed matches at that
          time. The model is refit each day on new results with the same
          design, and these numbers describe that design rather than any
          single day&apos;s refit.
        </p>
      ) : (
        <>
          <p className="text-sm text-muted">
            Computed on {fmtSummarizedAt(summary.summarized_at)} for dataset{" "}
            {summary.dataset_version}, model{" "}
            <code>{summary.model_version}</code>.
          </p>
          {showMismatch ? (
            <p className="text-sm text-muted">
              These evaluation numbers were computed for a different model
              build than the predictions on this site.
            </p>
          ) : null}
        </>
      )}
    </div>
  );
}
