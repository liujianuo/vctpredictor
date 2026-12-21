/*
 * FavouriteFlipNote.tsx — the conditional Tier-A headline for a flipped
 * top-ranked veto (roadmap P12; presentation_layer.md §7.2 Tier A: "If the
 * top-ranked veto's `p_a_wins_series` lands on the opposite side of 0.5 from
 * the overall, that is the headline claim and belongs in Tier A, not buried
 * in Tier C.").
 *
 * ## The flag is read, never recomputed (plan assumption 4)
 *
 * `RankedVeto.favorite_flips` is already defined on the wire (§6) as exactly
 * "this entry's `p_a_wins_series` is on the opposite side of 0.5 from the
 * overall `p_a_wins_series`". The frontend therefore reads
 * `top_vetos[0].favorite_flips` directly and does not compare the two
 * probabilities a second time — one implementation of a derived quantity,
 * per the §6 contract rule (the same rule that keeps `intervals_present` out
 * of TypeScript). `top_vetos` is already ranked, so the "top-ranked" veto is
 * simply index 0.
 *
 * ## Placement and prominence
 *
 * `OverallResultPanel` renders this above `SeriesHeadline`, so a flipped
 * favourite is the first thing on the panel. §7.2's warning is that burying
 * this claim beneath the chart or the per-map section would repeat the
 * Tier-C mistake, so the component is a bordered callout (`border-border` +
 * `bg-surface-raised`, both existing semantic tokens) rather than a quiet
 * line of muted text. No NEW tokens were added and `--vct-color-accent`
 * stays unspent (it is reserved for the ranked veto list, §9) — the emphasis
 * is carried by placement, the `font-medium` lead sentence, and the visible
 * text, not by a new colour channel.
 *
 * ## Degenerate input
 *
 * A `favorite_flips: true` entry whose own `p_a_wins_series` is exactly 0.5
 * is self-contradictory (nothing can be on the opposite side of 0.5 while
 * sitting on 0.5) and cannot name a flipped-to favourite; the component
 * renders nothing in that case rather than naming a team it cannot justify.
 * The same side classification and percentage formatting as
 * `SeriesHeadline` are reused from it (assumption 7: the helper is written
 * locally in this subtree instead of importing the P11 `FavouriteBadge`).
 */

import type { JSX } from "react";

import { SideSwatch } from "@/components/team";
import type { RankedVeto } from "@/data/loadArtifact";

import { favouriteSide, formatPercent } from "./SeriesHeadline";

/** Props of the favourite-flip note (see component doc). */
export interface FavouriteFlipNoteProps {
  /**
   * `fixture.top_vetos[0]` — the highest-ranked exact veto, or `undefined`
   * when the listing is empty. Only `favorite_flips`, `p_a_wins_series` and
   * `veto_probability` are read.
   */
  topVeto: RankedVeto | undefined;
  /** Team A's display name (used when the flipped-to favourite is team A). */
  teamAName: string;
  /** Team B's display name (used when the flipped-to favourite is team B). */
  teamBName: string;
}

/**
 * Renders the flip headline when the top-ranked veto flips the favourite,
 * and nothing otherwise (see the top-of-file notes).
 *
 * @param props.topVeto - The top-ranked `RankedVeto`, or `undefined` when
 *   `fixture.top_vetos` is empty.
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @returns An `<aside>` callout stating that the top-ranked veto flips the
 *   favourite, naming the flipped-to side with its whole-percent series win
 *   probability and the veto's `veto_probability` (shown to one decimal
 *   percent), or `null` when `topVeto` is `undefined`,
 *   `topVeto.favorite_flips` is `false`, or the entry's own
 *   `p_a_wins_series` is exactly 0.5 (a contradiction that cannot name a
 *   favourite).
 * @throws Nothing — `favouriteSide` and `formatPercent` are total functions
 *   over `number`, and `veto_probability.toFixed(1)` cannot throw for the
 *   schema-guaranteed finite number.
 */
export function FavouriteFlipNote({
  topVeto,
  teamAName,
  teamBName,
}: FavouriteFlipNoteProps): JSX.Element | null {
  if (topVeto === undefined || !topVeto.favorite_flips) {
    return null;
  }

  const side = favouriteSide(topVeto.p_a_wins_series);
  if (side === "even") {
    return null;
  }

  const flippedName = side === "a" ? teamAName : teamBName;
  const flippedProbability =
    side === "a" ? topVeto.p_a_wins_series : 1 - topVeto.p_a_wins_series;
  // One decimal (not whole percent): veto_probability is an exact joint
  // probability that ranges down to a few percent, so whole-percent rounding
  // would erase most of its information.
  const vetoProbabilityPercent = `${(topVeto.veto_probability * 100).toFixed(1)}%`;

  return (
    <aside className="flex flex-col gap-1 border border-border bg-surface-raised p-4">
      <p className="text-base font-medium">
        The top-ranked veto flips the favourite
      </p>
      <p className="max-w-prose text-sm">
        <span data-side={side}>
          <SideSwatch side={side} />
          {flippedName}
        </span>
        {" — "}
        {formatPercent(flippedProbability)} to win the series under that veto
        sequence, which carries a joint probability of {vetoProbabilityPercent}.
      </p>
    </aside>
  );
}
