/*
 * VetoImpactIndicator.tsx — the compact/full veto-impact label (P44,
 * contract v7).
 *
 * The level is computed in Python (`fixture.veto_impact` /
 * `forecast.veto_impact`) from `overall.veto_sensitivity.mean_band_width`;
 * this component owns no thresholds and no numbers. It maps the shipped
 * level to a three-segment grayscale meter, the visible label
 * `Veto impact: <level>`, and an accessible description (screen-reader
 * only in the compact row variant, visible in the full variant).
 *
 * Grayscale only: filled segments use `bg-muted`, empty ones `bg-border`.
 * No `title` attribute is used anywhere — the description is real text in
 * the accessibility tree.
 */

import type { JSX } from "react";

import type { VetoImpactLevel } from "@/data/loadArtifact";

/** Props of the veto-impact indicator. */
export interface VetoImpactIndicatorProps {
  /** The Python-computed veto-impact level. */
  level: VetoImpactLevel;
  /** Display variant: compact row label or full match-page label. */
  variant?: "compact" | "full";
}

/** The visible label prefix (rendered as `Veto impact: <level>`). */
export const VETO_IMPACT_LABEL = "Veto impact";

/** The general description sentence shared by every level. */
export const VETO_IMPACT_DESCRIPTION =
  "How much the predicted series result moves across the plausible map vetoes.";

/** Per-level description sentences appended to the general sentence. */
export const VETO_IMPACT_LEVEL_DESCRIPTIONS: Record<
  VetoImpactLevel,
  string
> = {
  low: "The likely vetoes barely move the predicted result.",
  moderate: "The likely vetoes move the predicted result somewhat.",
  high: "The likely vetoes move the predicted result noticeably.",
};

/** How many of the three meter segments each level fills. */
export const VETO_IMPACT_FILLED_SEGMENTS: Record<VetoImpactLevel, number> = {
  low: 1,
  moderate: 2,
  high: 3,
};

/** The three segment indices in display order. */
const SEGMENT_INDICES = [0, 1, 2] as const;

/**
 * Renders the veto-impact label with its three-step meter and description.
 *
 * @param props.level - The Python-computed `low` | `moderate` | `high`
 *   level.
 * @param props.variant - `"compact"` (default) renders the description as
 *   an `sr-only` span in reading flow; `"full"` renders it as visible
 *   `text-sm text-muted` text.
 * @returns A wrapper `<span data-veto-impact={level}>` containing the
 *   `aria-hidden` three-segment meter, the visible `Veto impact: <level>`
 *   text, and the general-plus-level description. No `title` attribute is
 *   rendered.
 * @throws Nothing — mapping a closed level enum to constants cannot throw.
 */
export function VetoImpactIndicator({
  level,
  variant = "compact",
}: VetoImpactIndicatorProps): JSX.Element {
  const filled = VETO_IMPACT_FILLED_SEGMENTS[level];
  const description =
    `${VETO_IMPACT_DESCRIPTION} ` +
    VETO_IMPACT_LEVEL_DESCRIPTIONS[level];
  return (
    <span
      data-veto-impact={level}
      className="inline-flex flex-wrap items-center gap-2"
    >
      <span
        aria-hidden="true"
        className="inline-flex shrink-0 items-center gap-0.5"
      >
        {SEGMENT_INDICES.map((index) => (
          <span
            key={index}
            data-filled={index < filled ? "true" : "false"}
            className={`h-1.5 w-3 rounded-sm ${
              index < filled ? "bg-muted" : "bg-border"
            }`}
          />
        ))}
      </span>
      <span className="text-xs text-muted">
        {`${VETO_IMPACT_LABEL}: ${level}`}
      </span>
      {variant === "compact" ? (
        <span className="sr-only">{description}</span>
      ) : (
        <span className="basis-full text-sm text-muted">
          {description}
        </span>
      )}
    </span>
  );
}
