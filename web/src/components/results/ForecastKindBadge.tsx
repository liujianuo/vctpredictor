/*
 * ForecastKindBadge.tsx — the P34 Live / Retrospective badge and its
 * one-line explanation.
 *
 * The badge names how the forecast shown for a finished match was made.
 * The full explanation is rendered beside the badge on the match page and
 * once per kind in the home Results legend; result rows show the label
 * only.
 */

import type { JSX } from "react";

/**
 * The label and one-line explanation for each forecast kind.
 *
 * `live` forecasts were logged before the match started; `retrospective`
 * forecasts were made after the event by a model retrained only on matches
 * before the match day.
 */
export const FORECAST_KIND_COPY: Record<
  "live" | "retrospective",
  { label: string; explanation: string }
> = {
  live: {
    label: "Live",
    explanation:
      "Logged before the match started and never changed afterwards.",
  },
  retrospective: {
    label: "Retrospective",
    explanation:
      "Made after the event by a model retrained only on matches played " +
      "before this match day.",
  },
};

/**
 * Looks up the copy for one forecast kind.
 *
 * @param kind - The wire `forecast_kind` value.
 * @returns The `{ label, explanation }` copy record for that kind.
 * @throws Error — when `kind` is neither `"live"` nor `"retrospective"`.
 */
export function forecastKindCopy(kind: string): {
  label: string;
  explanation: string;
} {
  if (kind === "live" || kind === "retrospective") {
    return FORECAST_KIND_COPY[kind];
  }
  throw new Error(`ForecastKindBadge: unknown forecast kind "${kind}"`);
}

/** Props of the forecast-kind badge (see component doc). */
export interface ForecastKindBadgeProps {
  /** The wire `forecast_kind` value. */
  kind: string;
  /** Whether to render the one-line explanation beside the label. */
  showExplanation?: boolean;
}

/**
 * Renders the forecast-kind badge, optionally with its explanation.
 *
 * @param props.kind - The wire `forecast_kind` value.
 * @param props.showExplanation - When true, render the one-line
 *   explanation after the label pill; default false.
 * @returns A `<span data-forecast-kind>` containing the bordered label
 *   pill and, when requested, a muted explanation span.
 * @throws Error — propagated from `forecastKindCopy` when `kind` is
 *   unknown.
 */
export function ForecastKindBadge({
  kind,
  showExplanation = false,
}: ForecastKindBadgeProps): JSX.Element {
  const copy = forecastKindCopy(kind);
  return (
    <span
      data-forecast-kind={kind}
      className="inline-flex items-baseline gap-x-2 text-sm"
    >
      <span className="border border-border px-1.5 text-xs font-medium uppercase tracking-wide">
        {copy.label}
      </span>
      {showExplanation ? (
        <span className="text-muted">{copy.explanation}</span>
      ) : null}
    </span>
  );
}
