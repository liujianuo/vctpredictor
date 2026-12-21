/*
 * VetoActionSequence.tsx — the seven-step veto sequence for the P13b Tier C
 * expanded per-veto detail (roadmap P13b; presentation_layer.md §7.2 Tier C
 * "Expanded": the ban/pick/decider sequence, plus §9's "The veto sequence is
 * genuinely a sequence" numbering exemption and tokens.md's "Numbered
 * markers" rule).
 *
 * ## A real ordered list, not a numbered-marker utility (decision 3)
 *
 * The sequence is the ONE place on the match-detail page where sequential
 * numbering is justified, so it is expressed with a native `<ol>` (whose
 * markers are the visible step numbers) and one plain-text sentence per
 * `<li>`. No `.vct-step` class, CSS counter, or other generic numbering
 * utility is introduced — tokens.md's "Numbered markers" section explicitly
 * forbids promoting one. `step_index` is 0-based on the wire; the native
 * list numbering is 1-based and is the visible step number.
 *
 * ## Wire order is rendered as given, never re-sorted (decision 3)
 *
 * `veto.actions` is consumed in the order the wire provides it (ascending
 * `step_index`), matching the positional-indexing convention the P10
 * primitives use for their fixed-order vectors. The component never sorts:
 * if the payload and this view disagree about step order, the discrepancy
 * is visible rather than silently normalised away.
 *
 * ## Exact sentence wording (decision 3, exported for tests)
 *
 * - ban: `"{team_name} bans {map_name}."`
 * - pick: `"{team_name} picks {map_name}."`
 * - decider: `"{map_name} is the decider."` — deliberately NO team clause,
 *   because `team`/`team_name` are null on the decider step by contract;
 *   rendering a team there would invent data.
 *
 * The three templates are exported so tests can pin the exact strings rather
 * than substrings, following the `MARGINAL_BANDS_CAPTION` /
 * `INTERVALS_ABSENT_NOTE` precedent.
 */

import type { JSX } from "react";

import { SideSwatch } from "@/components/team";
import type { VetoAction } from "@/data/loadArtifact";

/** Props of the seven-step veto sequence (see the component doc). */
export interface VetoActionSequenceProps {
  /**
   * `RankedVeto.actions`: the seven veto steps, one per `step_index`, already
   * in wire order. Rendered in the given order and never re-sorted; the
   * 0-based `step_index` is the React key.
   */
  actions: VetoAction[];
  /**
   * Team A's stable id. A ban/pick step whose `action.team` equals it is
   * prefixed with the A-side swatch; omit to render no swatches.
   */
  teamAId?: string;
  /**
   * Team B's stable id. A ban/pick step whose `action.team` equals it is
   * prefixed with the B-side swatch; omit to render no swatches.
   */
  teamBId?: string;
}

/**
 * Returns the swatch side for a veto step, or null when the step is a
 * decider, unresolved, or matches neither supplied team id.
 *
 * @param action - One wire veto step.
 * @param teamAId - Team A's stable id, or undefined when not supplied.
 * @param teamBId - Team B's stable id, or undefined when not supplied.
 * @returns `"a"` when the acting team id equals `teamAId`, `"b"` when it
 *   equals `teamBId`, otherwise null (including the decider step, whose
 *   `team` is null).
 * @throws Nothing.
 */
function swatchSideFor(
  action: VetoAction,
  teamAId: string | undefined,
  teamBId: string | undefined,
): "a" | "b" | null {
  if (action.action === "decider" || action.team === null) {
    return null;
  }
  if (teamAId !== undefined && action.team === teamAId) {
    return "a";
  }
  if (teamBId !== undefined && action.team === teamBId) {
    return "b";
  }
  return null;
}

/**
 * Formats a ban step as its exact sentence: `"{teamName} bans {mapName}."`.
 *
 * @param teamName - The acting team's display name (`VetoAction.team_name`
 *   on a ban step, which the wire contract guarantees non-null).
 * @param mapName - The banned map's normalized name (`VetoAction.map_name`).
 * @returns The ban sentence, e.g. `"Team Alpha bans Ascent."`.
 * @throws Nothing.
 */
export function formatBanSentence(teamName: string, mapName: string): string {
  return `${teamName} bans ${mapName}.`;
}

/**
 * Formats a pick step as its exact sentence: `"{teamName} picks {mapName}."`.
 *
 * @param teamName - The acting team's display name (`VetoAction.team_name`
 *   on a pick step, which the wire contract guarantees non-null).
 * @param mapName - The picked map's normalized name (`VetoAction.map_name`).
 * @returns The pick sentence, e.g. `"Team Alpha picks Lotus."`.
 * @throws Nothing.
 */
export function formatPickSentence(teamName: string, mapName: string): string {
  return `${teamName} picks ${mapName}.`;
}

/**
 * Formats the decider step as its exact sentence: `"{mapName} is the
 * decider."`. The team clause is deliberately absent — the decider step has
 * `team`/`team_name` null by contract.
 *
 * @param mapName - The forced final map's normalized name
 *   (`VetoAction.map_name`).
 * @returns The decider sentence, e.g. `"Sunset is the decider."`.
 * @throws Nothing.
 */
export function formatDeciderSentence(mapName: string): string {
  return `${mapName} is the decider.`;
}

/**
 * Returns the acting team's display name for a ban/pick step, failing loudly
 * when it is null.
 *
 * `VetoAction.team_name` is typed `string | null` because the hand-written
 * TS types are an honest supertype of what ajv accepts (see
 * `loadArtifact.ts` decision Q1), but the schema forbids null on a ban/pick
 * step. Inventing a placeholder team would attribute a map to the wrong
 * side, so a contract-violating payload fails here instead.
 *
 * @param action - A ban or pick step whose `team_name` must be present.
 * @returns The step's non-null `team_name`.
 * @throws Error — when `action.team_name` is null (the wire contract
 *   requires a team for every non-decider step).
 */
function requireTeamName(action: VetoAction): string {
  if (action.team_name === null) {
    throw new Error(
      `Veto step ${action.step_index} ("${action.action}") has no team_name; the wire contract requires one for every non-decider step.`,
    );
  }
  return action.team_name;
}

/**
 * Dispatches one wire action to its exact sentence (the three exported
 * templates above), failing loudly on an unknown action value.
 *
 * @param action - One `RankedVeto.actions` entry.
 * @returns The step's sentence in decision 3's exact wording.
 * @throws Error — when `action.action` is neither `"ban"`, `"pick"` nor
 *   `"decider"` (the schema enum is the only vocabulary this view renders),
 *   or propagated from `requireTeamName` when a ban/pick step carries no
 *   team.
 */
function formatActionSentence(action: VetoAction): string {
  switch (action.action) {
    case "ban":
      return formatBanSentence(requireTeamName(action), action.map_name);
    case "pick":
      return formatPickSentence(requireTeamName(action), action.map_name);
    case "decider":
      return formatDeciderSentence(action.map_name);
    default:
      throw new Error(
        `Unknown veto action "${action.action}" at step ${action.step_index}.`,
      );
  }
}

/**
 * Renders the seven-step veto sequence as a native ordered list (see the
 * top-of-file notes for the ordering and wording decisions).
 *
 * @param props.actions - The veto's steps, already in wire/`step_index`
 *   order; rendered in that order and keyed by `step_index`.
 * @param props.teamAId - Team A's stable id for the acting-side swatch.
 * @param props.teamBId - Team B's stable id for the acting-side swatch.
 * @returns A real `<ol>` whose native markers are the visible step numbers
 *   and whose `<li>`s each hold one exact ban/pick/decider sentence (`1.` for
 *   `step_index` 0, matching the 1-based display convention), optionally
 *   preceded by an `aria-hidden` side swatch when the acting team's id
 *   matches `teamAId`/`teamBId`.
 * @throws Error — propagated from `formatActionSentence` when an action
 *   value is unknown or a ban/pick step has no team; a malformed payload
 *   must not render a half-sentence silently.
 */
export function VetoActionSequence({
  actions,
  teamAId,
  teamBId,
}: VetoActionSequenceProps): JSX.Element {
  return (
    <ol className="flex list-decimal flex-col gap-1 pl-5 text-sm">
      {actions.map((action) => {
        const side = swatchSideFor(action, teamAId, teamBId);
        return (
          <li key={action.step_index}>
            {side === null ? null : <SideSwatch side={side} />}
            {formatActionSentence(action)}
          </li>
        );
      })}
    </ol>
  );
}
