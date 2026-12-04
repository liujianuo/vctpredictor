/*
 * MapLeverageGlyph.tsx — the conditional-pair ("dumbbell") glyph for the P14
 * match-detail Tier B map-leverage table (roadmap P14; presentation_layer.md
 * §7.2 Tier B: "the ranked `map_leverage` table: which maps swing the
 * outcome and by how much"; §9: extent, not annotated as text).
 *
 * ## What it draws
 *
 * Two conditional probabilities on ONE shared 0–1 track for team A's
 * series-win chance: `p_a_given_played` and `p_a_given_not`. A 50% midline
 * tick is drawn and labelled, so "which side of 0.5 each branch sits on"
 * is carried by POSITION against a labelled reference, not by colour
 * (decision 5).
 *
 * ## Encoding channels (decision 5, §9 "never colour alone")
 *
 *   1. POSITION/extent — both markers sit on the true 0–1 axis. The axis is
 *      never zoomed or normalised to the largest swing in the table
 *      (decision 6): a 0.04 swing must LOOK small, or the chart manufactures
 *      drama.
 *   2. SHAPE + visible text — the played marker is a filled CIRCLE, the
 *      not-played marker is a hollow SQUARE, and a two-item legend beneath
 *      the axis names each ("If played" / "If not played"). Shape differs
 *      between the markers as an element/geometry difference, not merely as
 *      a fill colour, so the pair stays distinguishable without colour.
 *
 * The joining segment is the visual "swing": its horizontal length is
 * |p_a_given_played − p_a_given_not| on the shared axis.
 *
 * ## Local, not a charts/ primitive (decision 5)
 *
 * This glyph has exactly one consumer (the Tier B panel), so it stays local
 * to `match-detail/` and the P10 `charts/` barrel contract is not widened for
 * it. Importing `svgSupport.tsx` sideways would couple the two sibling trees,
 * so the one rounding helper it needs is duplicated here (the same precedent
 * `SeriesHeadline.tsx` records for `formatPercent`).
 *
 * ## Wiring
 *
 * The glyph reads nothing itself: both conditional values and both names are
 * props. `n_games_backing` / interval fields are deliberately absent
 * (decision 13 — structural veto swing never merges with epistemic
 * uncertainty).
 */

import type { JSX } from "react";

import { formatPercent } from "./SeriesHeadline";

/** Props of the conditional-pair glyph (see the component doc). */
export interface MapLeverageGlyphProps {
  /**
   * `MapLeverage.p_a_given_played`: team A's series-win probability
   * conditional on this map being played. Drawn clamped to [0, 1]; the
   * `<title>` sentence uses the raw value.
   */
  pAGivenPlayed: number;
  /**
   * `MapLeverage.p_a_given_not`: team A's series-win probability
   * conditional on this map NOT being played. Drawn clamped to [0, 1]; the
   * `<title>` sentence uses the raw value.
   */
  pAGivenNot: number;
  /** The map's normalized name, used in the `<title>` sentence. */
  mapName: string;
  /** Team A's display name (the team whose chance the axis measures). */
  teamAName: string;
}

/** Drawing width of the glyph's viewBox (user units, not pixels). */
const GLYPH_VIEWBOX_WIDTH = 320;

/** Drawing height of the glyph's viewBox (track row + label row). */
const GLYPH_VIEWBOX_HEIGHT = 34;

/** Vertical centre of the 0–1 track inside the viewBox. */
const GLYPH_AXIS_Y = 16;

/**
 * Horizontal inset from each viewBox edge to the 0 and 1 ends of the track:
 * keeps a marker at exactly 0 or 1 fully inside the drawing. This is an
 * inset of the drawing, NOT an axis rescale — the mapping from value to
 * position stays linear and unzoomed.
 */
const GLYPH_MARKER_INSET = 6;

/** Radius of both markers, in viewBox user units. */
const GLYPH_MARKER_RADIUS = 3.5;

/**
 * Clamps a probability into [0, 1] for DRAWING only; a non-finite value maps
 * to 0 so the coordinate is always finite.
 *
 * The raw (unclamped) value is what the `<title>` sentence reports — clamping
 * exists so a malformed payload cannot put a marker outside the viewBox, not
 * so a wrong number can pass silently as a right one.
 *
 * @param probability - The conditional probability to clamp.
 * @returns `probability` bounded to [0, 1], or 0 when it is not finite.
 * @throws Nothing.
 */
function clampProbability(probability: number): number {
  if (!Number.isFinite(probability)) {
    return 0;
  }
  return Math.min(1, Math.max(0, probability));
}

/**
 * Rounds a computed SVG coordinate to two decimals so the emitted markup is
 * stable and readable (mirrors `roundSvg` in `charts/svgSupport.tsx`, which
 * is duplicated here rather than imported sideways — decision 5).
 *
 * @param value - The coordinate to round.
 * @returns `value` rounded to two decimal places.
 * @throws Nothing.
 */
function roundCoord(value: number): number {
  return Math.round(value * 100) / 100;
}

/**
 * Maps a probability to its x coordinate on the shared true 0–1 track.
 *
 * @param probability - The probability to place; clamped to [0, 1] for
 *   drawing.
 * @returns The x coordinate in viewBox user units, inside
 *   `[GLYPH_MARKER_INSET, GLYPH_VIEWBOX_WIDTH - GLYPH_MARKER_INSET]`.
 * @throws Nothing.
 */
function xForProbability(probability: number): number {
  return roundCoord(
    GLYPH_MARKER_INSET +
      clampProbability(probability) *
        (GLYPH_VIEWBOX_WIDTH - 2 * GLYPH_MARKER_INSET),
  );
}

/**
 * Renders the two-point conditional-pair glyph for one map's leverage row
 * (see the top-of-file encoding notes).
 *
 * @param props.pAGivenPlayed - Team A's series-win probability if the map is
 *   played (`MapLeverage.p_a_given_played`).
 * @param props.pAGivenNot - Team A's series-win probability if it is not
 *   played (`MapLeverage.p_a_given_not`).
 * @param props.mapName - The map's name, used in the `<title>` sentence.
 * @param props.teamAName - Team A's display name.
 * @returns An `<svg>` with a 0–1 track, a labelled 50% midline tick, a filled
 *   circle at "if played", a hollow square at "if not played", a joining
 *   segment between them, a two-item legend naming the marker shapes, and a
 *   `<title>` sentence ("If the veto reaches «map», «Team A» wins the series
 *   «x»% of the time; otherwise «y»%.") as the assistive-tech fallback.
 * @throws Nothing — `clampProbability` and `roundCoord` are total functions
 *   over `number`, and the sentence formatter handles any finite or
 *   non-finite input.
 */
export function MapLeverageGlyph({
  pAGivenPlayed,
  pAGivenNot,
  mapName,
  teamAName,
}: MapLeverageGlyphProps): JSX.Element {
  const playedX = xForProbability(pAGivenPlayed);
  const notPlayedX = xForProbability(pAGivenNot);
  const midlineX = GLYPH_VIEWBOX_WIDTH / 2;

  return (
    <svg
      viewBox={`0 0 ${GLYPH_VIEWBOX_WIDTH} ${GLYPH_VIEWBOX_HEIGHT}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: "block", width: "100%", height: "auto" }}
    >
      <title>
        {`If the veto reaches ${mapName}, ${teamAName} wins the series ` +
          `${formatPercent(pAGivenPlayed)} of the time; otherwise ` +
          `${formatPercent(pAGivenNot)}.`}
      </title>
      {/* The true 0–1 track. Length is fixed and unzoomed (decision 6). */}
      <line
        x1={GLYPH_MARKER_INSET}
        y1={GLYPH_AXIS_Y}
        x2={GLYPH_VIEWBOX_WIDTH - GLYPH_MARKER_INSET}
        y2={GLYPH_AXIS_Y}
        stroke="var(--vct-color-border)"
        strokeWidth={2}
      />
      {/* 50% midline tick plus its visible label: the side-of-0.5 channel. */}
      <line
        x1={midlineX}
        y1={GLYPH_AXIS_Y - 7}
        x2={midlineX}
        y2={GLYPH_AXIS_Y + 7}
        stroke="var(--vct-color-text)"
        strokeWidth={1}
      />
      <text
        x={midlineX}
        y={GLYPH_AXIS_Y - 10}
        textAnchor="middle"
        fontSize={8}
        fill="var(--vct-color-text-muted)"
      >
        50%
      </text>
      {/* The joining segment is the swing itself: length on the 0–1 axis. */}
      <line
        x1={Math.min(playedX, notPlayedX)}
        y1={GLYPH_AXIS_Y}
        x2={Math.max(playedX, notPlayedX)}
        y2={GLYPH_AXIS_Y}
        stroke="var(--vct-color-text)"
        strokeWidth={2}
      />
      {/* Played: filled circle. Not played: hollow square. Shape, not fill,
          is the marker's identity channel. */}
      <circle
        data-marker="played"
        cx={playedX}
        cy={GLYPH_AXIS_Y}
        r={GLYPH_MARKER_RADIUS}
        fill="var(--vct-color-text)"
      />
      <rect
        data-marker="not-played"
        x={roundCoord(notPlayedX - GLYPH_MARKER_RADIUS)}
        y={roundCoord(GLYPH_AXIS_Y - GLYPH_MARKER_RADIUS)}
        width={GLYPH_MARKER_RADIUS * 2}
        height={GLYPH_MARKER_RADIUS * 2}
        fill="none"
        stroke="var(--vct-color-text)"
        strokeWidth={1.5}
      />
      {/* Visible legend: the shape channel is never the sole carrier. */}
      <text
        x={GLYPH_MARKER_INSET}
        y={GLYPH_VIEWBOX_HEIGHT - 2}
        textAnchor="start"
        fontSize={8}
        fill="var(--vct-color-text-muted)"
      >
        If played
      </text>
      <text
        x={GLYPH_VIEWBOX_WIDTH - GLYPH_MARKER_INSET}
        y={GLYPH_VIEWBOX_HEIGHT - 2}
        textAnchor="end"
        fontSize={8}
        fill="var(--vct-color-text-muted)"
      >
        If not played
      </text>
    </svg>
  );
}
