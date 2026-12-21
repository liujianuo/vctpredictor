/*
 * DataBackingBadge.tsx — the grayscale data-backing text badge (P43,
 * contract v7).
 *
 * The level is computed in Python (`fixture.data_backing` /
 * `forecast.data_backing`) from the weaker side's prior completed map
 * count; this component maps the level to copy and never compares counts
 * or thresholds. The optional `limitedBelowMaps` prop is only used to
 * name the shipped threshold in the description sentence.
 *
 * Grayscale only: `border border-border rounded px-1.5 text-xs
 * text-muted`. A null backing means "not computed" and renders nothing.
 */

import type { JSX } from "react";

import type {
  DataBacking,
  DataBackingLevel,
} from "@/data/loadArtifact";

/** Props of the data-backing badge. */
export interface DataBackingBadgeProps {
  /** The Python-computed backing block, or null when not computed. */
  backing: DataBacking | null;
  /** Team A's display name, for the full variant's counts line. */
  teamAName: string;
  /** Team B's display name, for the full variant's counts line. */
  teamBName: string;
  /** `"compact"` (default) or `"full"`. */
  variant?: "compact" | "full";
  /**
   * `artifact.display_levels.data_backing.limited_below_maps`, when
   * available; used only to name the threshold in the description.
   */
  limitedBelowMaps?: number;
}

/** Visible badge labels per shipped level. */
export const DATA_BACKING_LABELS: Record<DataBackingLevel, string> = {
  solid: "Solid history",
  limited: "Limited history",
  no_history: "No history",
};

/** Description sentences used when the threshold number is available. */
export const DATA_BACKING_DESCRIPTIONS_WITH_LIMIT: Record<
  DataBackingLevel,
  string
> = {
  solid:
    "Both teams have at least {n} completed maps in the model's match " +
    "data before this forecast.",
  limited:
    "At least one team has fewer than {n} completed maps in the " +
    "model's match data before this forecast.",
  no_history:
    "At least one team has no completed maps in the model's match " +
    "data before this forecast.",
};

/** Description sentences used when the threshold number is absent. */
export const DATA_BACKING_DESCRIPTIONS: Record<DataBackingLevel, string> = {
  solid:
    "Both teams have a solid record of completed maps in the model's " +
    "match data before this forecast.",
  limited:
    "At least one team has limited match history in the model's match " +
    "data before this forecast.",
  no_history:
    "At least one team has no completed maps in the model's match " +
    "data before this forecast.",
};

/**
 * Formats one team's prior counts in the full variant's visible line.
 *
 * @param teamName - The team's display name.
 * @param matches - The team's completed match count.
 * @param maps - The team's completed map count.
 * @returns `"<name>: <n> map(s) from <m> match(es)"`, singularising one.
 * @throws Nothing.
 */
function formatTeamCounts(
  teamName: string,
  matches: number,
  maps: number,
): string {
  const mapWord = maps === 1 ? "map" : "maps";
  const matchWord = matches === 1 ? "match" : "matches";
  return `${teamName}: ${maps} ${mapWord} from ${matches} ${matchWord}`;
}

/**
 * Renders the data-backing badge, its description and (in the full
 * variant) the per-team counts.
 *
 * @param props.backing - The backing block, or null to render nothing.
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @param props.variant - `"compact"` (default; `sr-only` description) or
 *   `"full"` (visible description and per-team counts).
 * @param props.limitedBelowMaps - Optional shipped threshold number used
 *   in the description only.
 * @returns `null` when `backing` is null; otherwise a wrapper span with
 *   the grayscale pill (`data-data-backing={level}`), the description
 *   (`sr-only` in compact, visible in full) and, in full, the counts
 *   line. No `title` attribute is rendered.
 * @throws Nothing — mapping the closed level enum to constants cannot
 *   throw.
 */
export function DataBackingBadge({
  backing,
  teamAName,
  teamBName,
  variant = "compact",
  limitedBelowMaps,
}: DataBackingBadgeProps): JSX.Element | null {
  if (backing === null) {
    return null;
  }
  const level = backing.level;
  const hasLimit =
    limitedBelowMaps !== undefined && Number.isFinite(limitedBelowMaps);
  const rawDescription = hasLimit
    ? DATA_BACKING_DESCRIPTIONS_WITH_LIMIT[level].replace(
        "{n}",
        String(limitedBelowMaps),
      )
    : DATA_BACKING_DESCRIPTIONS[level];
  const counts =
    `${formatTeamCounts(
      teamAName,
      backing.team_a.matches,
      backing.team_a.maps,
    )} · ` +
    formatTeamCounts(
      teamBName,
      backing.team_b.matches,
      backing.team_b.maps,
    );
  return (
    <span
      className={
        variant === "full"
          ? "flex flex-col gap-1"
          : "inline-flex items-center gap-2"
      }
    >
      <span
        data-data-backing={level}
        className="w-fit border border-border rounded px-1.5 text-xs text-muted"
      >
        {DATA_BACKING_LABELS[level]}
      </span>
      {variant === "compact" ? (
        <span className="sr-only">{rawDescription}</span>
      ) : (
        <>
          <span className="text-sm text-muted">{rawDescription}</span>
          <span className="text-sm text-muted">{counts}</span>
        </>
      )}
    </span>
  );
}
