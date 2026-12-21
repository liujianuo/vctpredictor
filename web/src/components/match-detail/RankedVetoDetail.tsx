/*
 * RankedVetoDetail.tsx — the P13b Tier C expanded per-veto detail container
 * (roadmap P13b; presentation_layer.md §7.2 Tier C "Expanded"). This is the
 * single component `RankedVetoRow` mounts inside its disclosure panel; it
 * composes the three sections in the order §7.2's prose states:
 *
 *   1. `VetoActionSequence`  — the seven ban/pick/decider steps (a genuine
 *      sequence, the one place numbering is justified).
 *   2. `VetoPerMapDetail`    — the played maps' four-way outcome
 *      distributions with their inline backing counts and intervals.
 *   3. `VetoScorelineDetail` — this veto's own series scoreline
 *      distribution (no bands; a ranked veto has no `veto_sensitivity`).
 *
 * ## Why a thin container (decision 1)
 *
 * Mirrors the P12 `OverallResultPanel` composition pattern: the three
 * sections stay narrowly propped and independently unit-testable against a
 * real `RankedVeto` (e.g. a decider step with a null team, or an empty
 * `per_map`) without mounting the whole row/list, while this container only
 * wires them together.
 *
 * ## Scope
 *
 * Presentation only: it reads `veto.actions`, `veto.per_map` and
 * `veto.series_probabilities` and forwards `fixture.scoreline_labels`. It
 * never re-derives derived fields, never touches the disclosure mechanics
 * (owned by `RankedVetoRow`), and adds no focusable content, so the row's
 * Escape handling remains the only keyboard interaction on the panel.
 */

import type { JSX } from "react";

import type { RankedVeto } from "@/data/loadArtifact";

import { VetoActionSequence } from "./VetoActionSequence";
import { VetoPerMapDetail } from "./VetoPerMapDetail";
import { VetoScorelineDetail } from "./VetoScorelineDetail";

/** Props of the expanded ranked-veto detail container. */
export interface RankedVetoDetailProps {
  /**
   * The ranked veto whose expanded detail is rendered. This container reads
   * `actions`, `per_map` and `series_probabilities`; the collapsed summary
   * fields are owned by the enclosing `RankedVetoRow`.
   */
  veto: RankedVeto;
  /** Team A's display name, forwarded to the per-map bar labels. */
  teamAName: string;
  /** Team B's display name, forwarded to the per-map bar labels. */
  teamBName: string;
  /**
   * Team A's stable id, forwarded to `VetoActionSequence` so ban/pick
   * steps show the acting side's swatch. Optional.
   */
  teamAId?: string;
  /**
   * Team B's stable id, forwarded to `VetoActionSequence`. Optional.
   */
  teamBId?: string;
  /**
   * `fixture.scoreline_labels`: display labels parallel to
   * `veto.series_probabilities`, threaded down so the scoreline section can
   * render positional tick labels (the array is fixture-level and identical
   * for every veto because `best_of` is fixed).
   */
  scorelineLabels: string[];
}

/**
 * Renders a ranked veto's expanded detail: sequence, then per-map, then
 * scoreline (see the top-of-file order rationale).
 *
 * @param props.veto - The ranked veto to expand.
 * @param props.teamAName - Team A's display name.
 * @param props.teamBName - Team B's display name.
 * @param props.teamAId - Team A's stable id, forwarded to the sequence.
 * @param props.teamBId - Team B's stable id, forwarded to the sequence.
 * @param props.scorelineLabels - `fixture.scoreline_labels`, forwarded to the
 *   scoreline section.
 * @returns A layout `<div>` stacking `VetoActionSequence`,
 *   `VetoPerMapDetail` and `VetoScorelineDetail`, in that order. No wrapping
 *   element hides any child `<svg>` `<title>`.
 * @throws Error — propagated from the three sections when a vector is the
 *   wrong length, an interval is malformed, or a ban/pick step has no team
 *   (payload/view disagreements that must not render silently wrong).
 */
export function RankedVetoDetail({
  veto,
  teamAName,
  teamBName,
  teamAId,
  teamBId,
  scorelineLabels,
}: RankedVetoDetailProps): JSX.Element {
  return (
    <div className="flex flex-col gap-4">
      <VetoActionSequence
        actions={veto.actions}
        teamAId={teamAId}
        teamBId={teamBId}
      />
      <VetoPerMapDetail
        perMap={veto.per_map}
        teamAName={teamAName}
        teamBName={teamBName}
      />
      <VetoScorelineDetail
        probabilities={veto.series_probabilities}
        labels={scorelineLabels}
      />
    </div>
  );
}
