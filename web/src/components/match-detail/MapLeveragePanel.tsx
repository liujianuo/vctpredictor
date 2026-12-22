/*
 * MapLeveragePanel.tsx — the P14 match-detail Tier B container (roadmap P14;
 * presentation_layer.md §7.2 "Tier B — map leverage": "the ranked
 * `map_leverage` table: which maps swing the outcome and by how much.
 * `coverage_mass` must be shown here, plainly ... so the table reads as
 * partial rather than complete. When no map has meaningful swing, say so.").
 *
 * ## P15 move (decision 1)
 *
 * `coverageSentence` and `NO_COVERAGE_SENTENCE` moved to `./coverage` so
 * Tier B and Tier C share one implementation; this file imports and
 * re-exports them, keeping its existing public surface and tests intact.
 *
 * ## The four §5.4 correctness constraints, as the code expresses them
 *
 *   (a) COVERAGE ADJACENCY (decision 9). `coverageSentence` is rendered as
 *       plain visible text immediately above the table — not a footnote, not
 *       a tooltip, not a running total (§8: no "sums to" affordance; P15
 *       owns the fuller reconciliation note). The count is
 *       `top_vetos.length`; the percentage is whole-percent `formatPercent`
 *       of `coverage_mass`, except that a coverage under 0.5% reads
 *       "under 1%" so a tiny coverage never claims "0%". A listing with no
 *       vetos at all states that plainly instead (review 073 finding 2:
 *       "under 1%" would claim coverage that does not exist).
 *   (a2) SHAPE KEY (review 073 finding 1). The glyph's marker shapes are
 *       named in words exactly once per table, by `MapLeverageShapeKey`
 *       above it, rather than in a legend repeated under every row.
 *   (b) SCENARIO-SHAPED COPY (decision 12). Every phrase is conditioned on
 *       the veto branch — "if played", "if not", "Played in … of the
 *       likely-veto mass". Nothing says a map "favours" a team or has an
 *       "effect"; the panel never claims causation.
 *   (c) NO RE-DERIVATION (decision 2). `swing`, `p_played`, `flips_favorite`,
 *       the ranking and the degenerate-map skip all come from Python (P4
 *       D8/D9/D13). This file never re-sorts `map_leverage` (wire order IS
 *       the ranking) and never recomputes `swing` from the two conditionals.
 *   (d) STRUCTURAL ≠ EPISTEMIC (decision 13). No `interval_*` and no
 *       `n_games_backing` is read here; the glyph has no whiskers and
 *       nothing is summed with an interval width.
 *
 * ## Within-map flip vs the ranked list's flip (decision 3)
 *
 * `flips_favorite` on a `MapLeverage` row is the WITHIN-MAP flip: whether
 * `p_a_given_played` and `p_a_given_not` sit on opposite sides of 0.5. It is
 * a different field from a ranked veto's `favorite_flips` (whether that
 * whole veto's `p_a_wins_series` is on the opposite side of the overall
 * headline). The "Favourite" column therefore reads "Favourite changes: «X»
 * if played, «Y» if not" and never "flips the overall favourite". Team names
 * per branch come from `favouriteSide` (the existing 0.5 rule: exactly 0.5
 * is "even" and is never flagged as a flip by P4).
 *
 * ## Colour (decision 4)
 *
 * `--vct-color-accent` is reserved for the ranked veto list (§9 "the ranked
 * veto list is the one bold element"); Tier B "stays quiet". The within-map
 * flip is carried by the visible text label, not by colour, and no new token
 * is introduced, so `tokens.css` / `tokens.md` are untouched.
 *
 * ## Layout (decision 11)
 *
 * A semantic `<table>` whose ranking is explained in words by a visible
 * paragraph directly above the scroll region (P47: a `<caption>` is as wide
 * as its table, so at 390px its text ran off the right edge; the paragraph
 * owns the `id` and the table names itself through `aria-labelledby`),
 * `<th scope="col">` headers, and one `<tr>` per map with the map name as
 * `<th scope="row">`. No rank numbers or numbered markers (§9: ranking ≠
 * sequence). Mobile-first: the table sits in a horizontally scrollable
 * wrapper (`role="region"`, `aria-label`, `tabIndex={0}`) so a narrow
 * viewport scrolls the table instead of overflowing the page; the scroll
 * container is keyboard-reachable, which is what makes that acceptable
 * rather than a hidden-overflow failure. No cards, no uppercase
 * eyebrow label, no entrance animation. The section label is a plain `<p>`
 * by default and an `<h2>` when the page opts in via `labelAs="h2"`
 * (decision 1 — the match-detail page owns the heading hierarchy; this
 * panel stays neutral and lets the page choose through the prop).
 *
 * ## Uncalibrated threshold (decision 7 — MUST be revisited)
 *
 * `LEVERAGE_MEANINGFUL_SWING` is a documented, provisional cut point, not an
 * empirical one, exactly like the provisional P11 thresholds the old
 * row indicator used. It exists so the panel can say "the veto
 * has little effect here" instead of manufacturing drama (§9) when every
 * map's swing is small. The committed P7b corpus only distinguishes the note
 * being on (`edge_intervals_absent`: every |swing| = 0.04) from off
 * (`edge_unanimous_favourite`: max |swing| ≈ 0.064). It must be calibrated
 * once real artifacts carry a spread of swings.
 */

import { useId } from "react";
import type { JSX } from "react";

import { SideSwatch } from "@/components/team";
import type { Fixture, MapLeverage } from "@/data/loadArtifact";

import { MapLeverageGlyph, MapLeverageShapeKey } from "./MapLeverageGlyph";
import { favouriteSide, formatPercent } from "./SeriesHeadline";
import { coverageSentence, NO_COVERAGE_SENTENCE } from "./coverage";

// Re-export the shared coverage sentence (moved to ./coverage in P15,
// decision 1) so this file's existing public surface — and its tests —
// keep importing the two names from here unchanged.
export { coverageSentence, NO_COVERAGE_SENTENCE };

/** Props of the Tier B map-leverage panel (see the component doc). */
export interface MapLeveragePanelProps {
  /**
   * The fixture whose leverage table is rendered: one entry of
   * `Artifact.fixtures`. This panel reads `team_a.name`, `team_b.name`,
   * `coverage_mass`, `map_leverage` and `top_vetos.length` only; nothing is
   * re-derived from them (decision 2).
   */
  fixture: Fixture;
  /**
   * Which element renders `SECTION_LABEL`: `"p"` (default, the flat P14
   * layout) or `"h2"` (when the match-detail page opts into a heading
   * hierarchy). The visible text is `SECTION_LABEL` either way.
   */
  labelAs?: "p" | "h2";
  /**
   * The `id` placed on the label element. Only meaningful when `labelAs` is
   * `"h2"` — the page sets its enclosing `<section>`'s `aria-labelledby`
   * to this id so the landmark points at the heading.
   */
  labelId?: string;
}

/**
 * The section label rendered above the coverage sentence: plain visible
 * text, exported so tests pin the exact copy (the
 * `VETO_SCORELINE_LABEL` / `INTERVALS_ABSENT_NOTE` precedent).
 */
export const SECTION_LABEL = "Map leverage";

/**
 * The table's visible intro paragraph: it sits above the scroll region
 * (not a `<caption>`, which would be as wide as the table and clipped at
 * phone widths) and explains the ranking in words so the row order is not
 * an unexplained sort. It names the quantity being ranked without claiming
 * causation (decision 12); the table points at it through
 * `aria-labelledby`.
 */
export const TABLE_CAPTION =
  "Maps ranked by how much they move the result and how often they are " +
  "played in the likely vetos.";

/**
 * Provisional lower bound on |swing| for a map to count as "meaningful".
 * Uncalibrated — see the top-of-file caveat and decision 7.
 */
export const LEVERAGE_MEANINGFUL_SWING = 0.05;

/**
 * The note shown when the fixture HAS leverage rows but none of them clears
 * `LEVERAGE_MEANINGFUL_SWING` and none flips the within-map favourite. The
 * threshold is interpolated so the sentence can never drift from the
 * constant. Scenario-shaped and team-neutral: it names no map and no
 * favourite (decision 12).
 */
export const LITTLE_EFFECT_NOTE =
  "The veto has little effect here: no map moves either team's series " +
  `win chance by more than ${LEVERAGE_MEANINGFUL_SWING * 100} points in ` +
  "the likely vetos.";

/**
 * The note shown when `map_leverage` is empty — every map is degenerate
 * (played in all or none of the top-N) or there are no top vetos at all.
 * A designed state, not a blank: it states the absence and its reason
 * (decision 8). The coverage sentence still renders above it.
 */
export const NO_LEVERAGE_NOTE =
  "No map separates the likely vetos — each one is played in all of them " +
  "or in none of them.";

/**
 * Returns whether any leveraged map has a swing worth calling out.
 *
 * True iff some row's |`swing`| reaches `LEVERAGE_MEANINGFUL_SWING` OR that
 * row flips the within-map favourite (a flip is meaningful at any swing
 * size, because it changes which team is favoured if the map is played).
 * An empty list returns `false`, but callers distinguish "empty" from
 * "small" themselves (`NO_LEVERAGE_NOTE` vs `LITTLE_EFFECT_NOTE`).
 *
 * @param rows - The fixture's `map_leverage` entries, in wire (ranked)
 *   order. Only read, never sorted or mutated.
 * @returns `true` when at least one row is meaningful, `false` otherwise
 *   (including for an empty list).
 * @throws Nothing — reads two numeric/boolean fields per row.
 */
export function hasMeaningfulLeverage(rows: MapLeverage[]): boolean {
  return rows.some(
    (row) =>
      Math.abs(row.swing) >= LEVERAGE_MEANINGFUL_SWING || row.flips_favorite,
  );
}

/**
 * Formats a swing as signed whole percentage points.
 *
 * `MapLeverage.swing` is a probability difference (team A's chance if
 * played minus if not), so it is displayed in points: whole numbers, signed
 * from team A's perspective, with a typographic minus (U+2212) for
 * negatives and "±0 pts" when rounding lands on zero (so a −0.4% swing
 * never renders as "-0 pts" or as a direction it does not have).
 *
 * @param swing - `MapLeverage.swing`, normally in [-1, 1].
 * @returns `"+«n» pts"` for a positive rounded swing, `"−«n» pts"` for a
 *   negative one, and `"±0 pts"` when the rounded value is zero (including a
 *   non-finite input).
 * @throws Nothing.
 */
export function formatSwingPoints(swing: number): string {
  const points = Number.isFinite(swing) ? Math.round(swing * 100) : 0;
  if (points > 0) {
    return `+${points} pts`;
  }
  if (points < 0) {
    return `−${Math.abs(points)} pts`;
  }
  return "±0 pts";
}

/**
 * Names whichever team is favoured at one conditional probability, using the
 * existing 0.5 rule (`favouriteSide`): exactly 0.5 names neither team and
 * reads "even" (decision 3 — no new 0.5 rule is introduced here).
 *
 * @param probability - A conditional team-A series-win probability
 *   (`p_a_given_played` or `p_a_given_not`).
 * @param teamAName - Team A's display name.
 * @param teamBName - Team B's display name.
 * @returns `teamAName` above 0.5, `teamBName` below 0.5, `"even"` at exactly
 *   0.5 or when the value is not finite.
 * @throws Nothing.
 */
function favouriteNameAt(
  probability: number,
  teamAName: string,
  teamBName: string,
): string {
  const side = favouriteSide(probability);
  if (side === "a") {
    return teamAName;
  }
  if (side === "b") {
    return teamBName;
  }
  return "even";
}

/**
 * Builds the "Favourite" cell's text for one map row.
 *
 * Describes the WITHIN-MAP flip only (decision 3): which team is favoured if
 * the map is played versus if it is not. A row that does not flip reads
 * "No change" — the columns around it already show the two probabilities.
 *
 * @param row - One `MapLeverage` entry (its `flips_favorite` decides which
 *   sentence is returned).
 * @param teamAName - Team A's display name.
 * @param teamBName - Team B's display name.
 * @returns `"No change"` when the row does not flag a flip, otherwise
 *   `"Favourite changes: «played-side» if played, «not-side» if not"`, where
 *   each side is a team name (or "even" at exactly 0.5).
 * @throws Nothing.
 */
function favouriteChangeLabel(
  row: MapLeverage,
  teamAName: string,
  teamBName: string,
): string {
  if (!row.flips_favorite) {
    return "No change";
  }
  const ifPlayed = favouriteNameAt(
    row.p_a_given_played,
    teamAName,
    teamBName,
  );
  const ifNot = favouriteNameAt(row.p_a_given_not, teamAName, teamBName);
  return `Favourite changes: ${ifPlayed} if played, ${ifNot} if not`;
}

/**
 * Builds the "Played" cell's text for one map row: the play probability plus
 * the inline backing count (decision 10 — visible, never tooltipped, and
 * never filtered away; a backing of 1 is stated honestly).
 *
 * @param row - One `MapLeverage` entry.
 * @param topVetoCount - `fixture.top_vetos.length`, the denominator of the
 *   "«n» of «N» vetos" clause.
 * @returns `"Played in «pct» of the likely-veto mass («n» of «N» vetos)"`.
 * @throws Nothing.
 */
function playedSentence(row: MapLeverage, topVetoCount: number): string {
  return (
    `Played in ${formatPercent(row.p_played)} of the likely-veto mass ` +
    `(${row.n_vetos_backing} of ${topVetoCount} vetos)`
  );
}

/**
 * Renders the Tier B map-leverage panel for one fixture (see the
 * top-of-file notes for the encoding and copy decisions).
 *
 * @param props.fixture - The fixture whose `map_leverage` and
 *   `coverage_mass` are displayed; team names, the coverage sentence and the
 *   backing denominators come from the same object.
 * @param props.labelAs - `"p"` (default) or `"h2"` for the `SECTION_LABEL`
 *   element (the page chooses; see the prop doc).
 * @param props.labelId - The label element's `id` when `labelAs` is `"h2"`.
 * @returns A `<div>` with, in order: the `SECTION_LABEL` element (a `<p>` by
 *   default, an `<h2>` when `labelAs` is `"h2"`), the always-rendered
 *   `coverageSentence` paragraph (which states the absence when there are no
 *   vetos), and then exactly one of (i) `NO_LEVERAGE_NOTE` when
 *   `map_leverage` is empty, or (ii) the optional `LITTLE_EFFECT_NOTE`, the
 *   `MapLeverageShapeKey` legend, the `TABLE_CAPTION` paragraph, and the
 *   scroll region holding the leverage table. The table names itself with
 *   `aria-labelledby` pointing at the caption paragraph, has no `<caption>`,
 *   and has one `<tr>` per `map_leverage` entry in wire order (keyed by
 *   `map_name`), each carrying a `MapLeverageGlyph` plus the "if played ·
 *   if not" percentages.
 * @throws Nothing — every helper it calls is total over the wire types.
 */
export function MapLeveragePanel({
  fixture,
  labelAs = "p",
  labelId,
}: MapLeveragePanelProps): JSX.Element {
  const rows = fixture.map_leverage;
  const topVetoCount = fixture.top_vetos.length;
  // P47: the intro line is a paragraph above the scroll region so it wraps
  // at phone widths; the table names itself through aria-labelledby.
  const captionId = useId();
  const teamAName = fixture.team_a.name;
  const teamBName = fixture.team_b.name;

  return (
    <div className="flex flex-col gap-3">
      {/* Visible label; a plain <p> by default, an <h2> only when the
          match-detail page opts in via labelAs (decision 1 — the page owns
          the heading hierarchy, this panel stays neutral). */}
      {labelAs === "h2" ? (
        <h2 id={labelId} className="text-base font-medium">
          {SECTION_LABEL}
        </h2>
      ) : (
        <p className="text-base font-medium">{SECTION_LABEL}</p>
      )}
      <p className="max-w-prose text-sm">
        {coverageSentence(topVetoCount, fixture.coverage_mass)}
      </p>
      {rows.length === 0 ? (
        <p className="max-w-prose text-sm text-muted">{NO_LEVERAGE_NOTE}</p>
      ) : (
        <>
          {hasMeaningfulLeverage(rows) ? null : (
            <p className="max-w-prose text-sm text-muted">
              {LITTLE_EFFECT_NOTE}
            </p>
          )}
          {/* One shape key for the whole table: the glyph markers' meanings
              are named in words once, adjacent to the table (review 073
              finding 1), not repeated under every row. */}
          <MapLeverageShapeKey />
          {/* Visible intro paragraph outside the scroll region (P47): a
              <caption> is as wide as the table and was clipped on phones. */}
          <p id={captionId} className="max-w-prose text-sm text-muted">
            {TABLE_CAPTION}
          </p>
          <div
            role="region"
            aria-label="Map leverage table"
            tabIndex={0}
            className="overflow-x-auto"
          >
            <table
              aria-labelledby={captionId}
              className="w-full min-w-[34rem] border-collapse text-sm"
            >
              <thead>
                <tr className="border-b border-border text-left">
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Map
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Played
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    <SideSwatch side="a" />
                    {teamAName}&apos;s series chance
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    <SideSwatch side="a" />
                    {teamAName} swing
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Favourite
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.map_name} className="border-b border-border">
                    <th scope="row" className="py-2 pr-3 text-left font-normal">
                      {row.map_name}
                    </th>
                    <td className="py-2 pr-3 align-middle">
                      {playedSentence(row, topVetoCount)}
                    </td>
                    <td className="min-w-[12rem] py-2 pr-3 align-middle">
                      <MapLeverageGlyph
                        pAGivenPlayed={row.p_a_given_played}
                        pAGivenNot={row.p_a_given_not}
                        mapName={row.map_name}
                        teamAName={teamAName}
                      />
                      <span className="text-xs text-muted">
                        {`${formatPercent(row.p_a_given_played)} if played · ` +
                          `${formatPercent(row.p_a_given_not)} if not`}
                      </span>
                    </td>
                    <td className="py-2 pr-3 align-middle">
                      {formatSwingPoints(row.swing)}
                    </td>
                    <td className="py-2 pr-3 align-middle">
                      {favouriteChangeLabel(row, teamAName, teamBName)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
