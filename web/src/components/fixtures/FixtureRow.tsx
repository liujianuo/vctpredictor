/*
 * FixtureRow.tsx — one row of the P11 fixture list (roadmap P11;
 * presentation_layer.md §7.1's per-row field list: "both team names, event,
 * scheduled time, the favourite with `p_a_wins_series`, the data-backing
 * badge, and ... a compact veto-impact indicator").
 *
 * ## Shape: a list row, not a card
 *
 * §7.1 asks for a ten-item scannable list, and tokens.md's §9 checklist
 * warns against "identical rounded cards for dissimilar content". This row is
 * therefore a bordered `<li>` separated by a hairline rule inside the parent
 * `<ul>`, not a floating rounded card. It is a flat, non-expandable row:
 * P13a's expand/collapse disclosure model is explicitly out of scope here.
 *
 * Layout is a single column that wraps to a two-column (identity | result)
 * arrangement from Tailwind's `sm` breakpoint up, so the row stays legible
 * narrow and scannable wide without a separate mobile component.
 *
 * ## A/B position channel
 *
 * Team A is always first in DOM order (and so left on wide layouts) and
 * team B always second — never swapped by who is favoured (tokens.md "A/B").
 * Each team is rendered with `TeamMark`, which supplies the per-record
 * colour swatch, the VLR logo thumbnail (or monogram fallback) and the
 * visible team name — position, mark and label are all present. The
 * favourite is carried by `FavouriteBadge`, so colour never means
 * "favourite".
 */

import Link from "next/link";
import type { JSX } from "react";

import { TeamMark } from "@/components/team";
import type { Fixture } from "@/data/loadArtifact";
import { matchHref } from "@/routes";

import { DataBackingBadge } from "./DataBackingBadge";
import { FavouriteBadge } from "./FavouriteBadge";
import { FixtureTimestamp } from "./FixtureTimestamp";
import { VetoImpactIndicator } from "./VetoImpactIndicator";

/** Props of one fixture list row (see component doc). */
export interface FixtureRowProps {
  /**
   * The fixture to render: one entry of `Artifact.fixtures`. Only the §7.1
   * fields shown here are read (teams, event, best_of, scheduled_at,
   * `overall.p_a_wins_series`, `bo5_unvalidated` for the P19
   * experimental-format marker, the v7 `data_backing` badge and
   * `veto_impact` level).
   */
  fixture: Fixture;
  /**
   * Whether to include the event name in the row's metadata line
   * (default `true`). Set to `false` when the row is already nested under
   * its event's section, so the event name is not repeated per row (P41b).
   */
  showEvent?: boolean;
}

/**
 * Renders one fixture as a list row (see the top-of-file shape and A/B notes).
 *
 * @param props.fixture - The fixture record to render.
 * @param props.showEvent - Whether the metadata line includes the event
 *   name (default `true`); when `false` the line shows only the best-of
 *   format (and the Bo5 marker when applicable).
 * @returns An `<li>` (must be placed inside the `FixtureList` `<ul>`) with the
 *   team names (a single link to the match detail page), optional event,
 *   best-of (plus a muted `data-bo5-marker` "experimental format" suffix
 *   when `bo5_unvalidated` is true), favourite badge with the
 *   data-backing badge on the same wrapped line, local-aware scheduled
 *   time, and the veto-impact indicator. `match_id` drives the row's
 *   `matchHref` link target.
 * @throws Nothing — every child component handles its own malformed-input
 *   cases internally; this is pure composition.
 */
export function FixtureRow({
  fixture,
  showEvent = true,
}: FixtureRowProps): JSX.Element {
  return (
    <li className="flex flex-col gap-2 border-b border-border py-4 sm:flex-row sm:items-start sm:justify-between sm:gap-6">
      <div className="flex flex-col gap-1">
        {/* One link per row, the row's only interactive element: the
            "A vs B" line names both teams so the link text is
            unambiguous, and the global :focus-visible rule (globals.css)
            supplies the visible keyboard-focus ring. */}
        <Link
          href={matchHref(fixture.match_id)}
          className="flex flex-wrap items-baseline gap-x-2 text-base font-medium"
        >
          <TeamMark team={fixture.team_a} />
          <span className="text-sm font-normal text-muted">vs</span>
          <TeamMark team={fixture.team_b} />
        </Link>
        <p className="text-sm text-muted">
          {showEvent ? `${fixture.event} · ` : null}
          {fixture.best_of}
          {fixture.bo5_unvalidated ? (
            <span data-bo5-marker> · experimental format</span>
          ) : null}
        </p>
      </div>
      <div className="flex flex-col gap-1 sm:items-end">
        <div className="flex flex-wrap items-center gap-2 sm:justify-end">
          <FavouriteBadge
            teamAName={fixture.team_a.name}
            teamBName={fixture.team_b.name}
            pAWinsSeries={fixture.overall.p_a_wins_series}
          />
          <DataBackingBadge
            backing={fixture.data_backing}
            teamAName={fixture.team_a.name}
            teamBName={fixture.team_b.name}
            variant="compact"
          />
        </div>
        <FixtureTimestamp scheduledAt={fixture.scheduled_at} />
        <VetoImpactIndicator
          level={fixture.veto_impact}
          variant="compact"
        />
      </div>
    </li>
  );
}
