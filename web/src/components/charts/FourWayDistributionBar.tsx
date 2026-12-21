/*
 * FourWayDistributionBar.tsx — the four-way stacked distribution bar
 * (roadmap P10, presentation_layer.md §7.2 "four distinguishable states",
 * §9). Consumed from P12/P13b onward: Tier C's expanded per-map display
 * passes `PerMap.probabilities` (and `PerMap.interval_low`/`interval_high`
 * when populated); Tier C rows show one of these per played map.
 *
 * ## Layout (plan item 5's orientation call — recorded)
 *
 * A single horizontal 100%-stacked bar: matches the "distribution bar"
 * phrasing, reads naturally inside a compact list row, and is the shape
 * the roadmap's ten-item-list and collapsed-row requirements point at.
 * Segment widths are strictly proportional to the probabilities — no
 * minimum-width floor (the real fixture corpus's smallest OT probability
 * is 0.1 = 10% of the bar; a floor may become a follow-up if a future
 * export produces near-zero values, out of scope here).
 *
 * ## Colour composition
 *
 * A/B → per-record team colour (`var(--vct-team-a)` / `var(--vct-team-b)`
 * base fills, resolved from the enclosing `.vct-team-scope`'s inline
 * contract colours); regulation/overtime → texture channel (flat vs the
 * SVG-native hatch from svgSupport.tsx, whose stripe colour/opacity
 * exactly mirrors `--vct-texture-overtime`'s surface-raised-at-55%
 * formula). Because the two sides can be similar or both neutral, every
 * interior segment boundary draws a thin separator line in
 * `var(--vct-color-surface)`; the four states stay distinguishable with
 * no additional hue. The `--vct-color-overtime` gray token is not
 * consumed here; see svgSupport.tsx's top-of-file block for the full
 * reasoning. In-segment labels paint their glyphs in `ON_FILL_LABEL_INK`
 * (the text ink) with a surface-coloured halo stroke (`ON_FILL_HALO`,
 * `paint-order: stroke`), never a team variable; the text-to-halo contrast
 * is therefore the text-on-surface pair, while the halo-to-fill boundary
 * keeps the 3:1 guarantee the contrast test checks for every shipped team
 * colour in both themes.
 *
 * ## Positional indexing (decision D / §6 contract rule — load-bearing)
 *
 * `probabilities` is consumed strictly in index order
 * `[A-regulation, A-OT, B-OT, B-regulation]` — never sorted by value, even
 * though sorting would visually cluster the two large segments. The
 * rendered DOM order IS the input order; a test pins this against a
 * deliberately non-monotonic vector.
 *
 * ## Interval whiskers
 *
 * When `intervalLow`/`intervalHigh` are non-null, an `IntervalWhiskers`
 * I-beam is drawn beneath each segment, centred on the segment's midpoint
 * with horizontal extent = the interval width mapped into axis units
 * (spanning `[intervalLow[i], intervalHigh[i]]` as a centred width — the
 * epistemic-CI convention for a part of a stack). The extent is NEVER
 * clamped: the plain, unclamped slice centre is passed straight to
 * `IntervalWhiskers`, which draws the full honest interval span, so a
 * wide interval may reach past its slice into a neighbour or past the
 * viewBox edge (visually clipped only at the SVG boundary) — honest
 * rather than misleading. "Not computed" is `null`, never zero: when the
 * arrays are null no whiskers render at all.
 *
 * ## Label channel (tokens.md: colour/texture alone is single-channel)
 *
 * Each segment carries a visible in-segment label when its width allows
 * (team label for the regulation segments, "OT" for both overtime
 * segments), and every segment additionally exposes its literal percentage
 * via an SVG <title> regardless of width. Visible labels are supplementary:
 * the accessible name stays in the `<title>`, and no `<text>` fill or
 * stroke is ever a team variable — the glyphs are text ink outlined by a
 * surface-coloured halo so they stay legible over any team fill.
 */

import { useId } from "react";
import type { JSX } from "react";

import {
  BAR_THICKNESS,
  FOUR_WAY_VIEWBOX_HEIGHT,
  FOUR_WAY_VIEWBOX_WIDTH,
  MIN_VISIBLE_SEGMENT_LABEL_WIDTH,
  ON_FILL_HALO,
  ON_FILL_HALO_WIDTH,
  ON_FILL_LABEL_INK,
  OvertimeHatchPattern,
  WHISKER_Y,
  pct,
  roundSvg,
  textFits,
} from "./svgSupport";
import { IntervalWhiskers } from "./IntervalWhiskers";

/** One outcome cell of the four-way bar. */
interface FourWaySegment {
  /** 0-based index in the fixed [A-reg, A-OT, B-OT, B-reg] order. */
  index: 0 | 1 | 2 | 3;
  /** Segment width as a fraction of the whole bar (its probability). */
  fraction: number;
  /** Segment start as a fraction of the whole bar. */
  startFraction: number;
}

/**
 * The four-way stacked distribution bar (A-regulation / A-OT / B-OT /
 * B-regulation).
 *
 * Wire-field mapping for P11–P14: pass `PerMap.probabilities` as
 * `probabilities`, and `PerMap.interval_low` / `PerMap.interval_high` as
 * `intervalLow` / `intervalHigh` when non-null (length-4 vectors in the
 * same fixed OUTCOME_LABELS order). The wire `PerMap` types declare these
 * as `number[]`, so the consumer narrows to the length-4 tuple this
 * component's contract requires (the four-way encoding only exists for
 * 4-outcome map distributions). `n_games_backing` is deliberately NOT a
 * prop: §7.2 asks for it "visible, not tooltipped" as adjacent caption
 * text in Tier C, which P12/P13b compose beside this primitive — the bar
 * itself never renders the backing count.
 *
 * @param props.probabilities - Four map-outcome probabilities in fixed
 *   index order `[A-regulation, A-OT, B-OT, B-regulation]` (positional —
 *   never re-sorted). Expected to sum to ~1; rendered proportionally.
 * @param props.intervalLow - Lower epistemic-interval endpoints in the
 *   same fixed index order, or null when intervals were not computed
 *   (`intervals_present: false`) — nullable means "not computed", never
 *   zero, and null suppresses all whiskers.
 * @param props.intervalHigh - Upper epistemic-interval endpoints; must be
 *   null exactly when `intervalLow` is null.
 * @param props.teamALabel - Visible label for team A's segments and its
 *   share of the <title> breakdown (defaults to "A").
 * @param props.teamBLabel - Visible label for team B's segments and its
 *   share of the <title> breakdown (defaults to "B").
 * @returns An `<svg>` element rendering the stacked bar (plus hatch defs,
 *   labels and optional whiskers); the root carries a <title> with the
 *   full per-segment percentage breakdown.
 * @throws Nothing (the component performs no I/O; malformed inputs render
 *   proportionally as given).
 */
export function FourWayDistributionBar({
  probabilities,
  intervalLow = null,
  intervalHigh = null,
  teamALabel = "A",
  teamBLabel = "B",
}: FourWayDistributionBarProps): JSX.Element {
  // useId()-scoped hatch pattern id: P13a's ten-item list mounts many
  // instances on one page, so ids must never be a shared hard-coded string
  // (see svgSupport.tsx top-of-file note). React 19 ids are CSS-safe.
  const patternId = `vct-ot-${useId()}`;

  const total = probabilities.reduce((sum, p) => sum + p, 0);
  const segments: FourWaySegment[] = probabilities.map(
    (fraction, index) => ({
      index: index as 0 | 1 | 2 | 3,
      fraction,
      startFraction: probabilities
        .slice(0, index)
        .reduce((sum, p) => sum + p, 0),
    }),
  );

  // Fraction of the bar width covered by each segment, normalised so the
  // four fractions sum to exactly 1 (defensive: input vectors are expected
  // to sum to ~1 already; normalising keeps the bar a true 100% stack).
  const normalised = segments.map((segment) => ({
    ...segment,
    fraction: total === 0 ? 0 : segment.fraction / total,
    startFraction: total === 0 ? 0 : segment.startFraction / total,
  }));

  const hasWhiskers =
    intervalLow !== null &&
    intervalHigh !== null &&
    intervalLow.length === 4 &&
    intervalHigh.length === 4;

  const segmentNames = [
    `${teamALabel} regulation`,
    `${teamALabel} overtime`,
    `${teamBLabel} overtime`,
    `${teamBLabel} regulation`,
  ] as const;

  return (
    <svg
      viewBox={`0 0 ${FOUR_WAY_VIEWBOX_WIDTH} ${FOUR_WAY_VIEWBOX_HEIGHT}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: "block", width: "100%", height: "auto" }}
    >
      <title>
        {`Four-way outcome distribution — ${normalised
          .map(
            (segment) =>
              `${segmentNames[segment.index]} ${pct(segment.fraction)}`,
          )
          .join(", ")}`}
      </title>
      <defs>
        <OvertimeHatchPattern id={patternId} />
      </defs>
      {normalised.map((segment) => {
        const x = roundSvg(segment.startFraction * FOUR_WAY_VIEWBOX_WIDTH);
        const width = roundSvg(segment.fraction * FOUR_WAY_VIEWBOX_WIDTH);
        const centreX =
          (segment.startFraction + segment.fraction / 2) *
          FOUR_WAY_VIEWBOX_WIDTH;
        const isTeamA = segment.index === 0 || segment.index === 1;
        const isOvertime = segment.index === 1 || segment.index === 2;
        const baseColour = isTeamA
          ? "var(--vct-team-a)"
          : "var(--vct-team-b)";
        const label =
          segment.index === 0
            ? teamALabel
            : segment.index === 3
              ? teamBLabel
              : "OT";
        const showLabel =
          textFits(label, width) && width >= MIN_VISIBLE_SEGMENT_LABEL_WIDTH;
        const title = `${segmentNames[segment.index]} ${pct(
          segment.fraction,
        )}`;
        return (
          <g key={segment.index}>
            <title>{title}</title>
            <rect
              x={x}
              y={BAR_THICKNESS / 2}
              width={width}
              height={BAR_THICKNESS}
              style={{ fill: baseColour }}
            />
            {isOvertime ? (
              // The hatch overlay carries NO fill of its own (it paints
              // stripes only) and must not swallow pointer events meant for
              // the group's <title>; see svgSupport.tsx.
              <rect
                x={x}
                y={BAR_THICKNESS / 2}
                width={width}
                height={BAR_THICKNESS}
                fill={`url(#${patternId})`}
                pointerEvents="none"
              />
            ) : null}
            {segment.index > 0 &&
            segment.fraction > 0 &&
            segment.startFraction > 0 ? (
              // Interior boundary separator: keeps adjacent segments
              // legible when the two team colours are similar or both
              // neutral (surface ink, never a team colour).
              <line
                x1={x}
                y1={BAR_THICKNESS / 2}
                x2={x}
                y2={BAR_THICKNESS / 2 + BAR_THICKNESS}
                style={{ stroke: "var(--vct-color-surface)" }}
                strokeWidth={1}
                pointerEvents="none"
                data-segment-separator
              />
            ) : null}
            {showLabel ? (
              // Text-ink glyphs outlined by a surface-coloured halo
              // (paint-order: stroke) so the label keeps text-on-surface
              // contrast over any team fill; the halo-to-fill edge keeps
              // the 3:1 non-text guarantee.
              <text
                x={roundSvg(centreX)}
                y={BAR_THICKNESS}
                textAnchor="middle"
                dominantBaseline="central"
                style={{ fill: ON_FILL_LABEL_INK, stroke: ON_FILL_HALO }}
                strokeWidth={ON_FILL_HALO_WIDTH}
                strokeLinejoin="round"
                paintOrder="stroke"
                fontSize={8}
              >
                {label}
              </text>
            ) : null}
          </g>
        );
      })}
      {hasWhiskers
        ? normalised.map((segment) => {
            const low = intervalLow![segment.index];
            const high = intervalHigh![segment.index];
            if (low === null || high === null) {
              return null;
            }
            // The segment's true midpoint, passed through UNCLAMPED (no
            // toExtent): IntervalWhiskers maps the full interval width
            // around this centre per its own geometry contract, so a wide
            // interval stays centred on the slice it annotates and shows
            // its honest extent even past the viewBox edge.
            const centreX =
              (segment.startFraction + segment.fraction / 2) *
              FOUR_WAY_VIEWBOX_WIDTH;
            return (
              <IntervalWhiskers
                key={`whisker-${segment.index}`}
                centreX={roundSvg(centreX)}
                intervalLow={low}
                intervalHigh={high}
                unitsPerProbability={FOUR_WAY_VIEWBOX_WIDTH}
                y={WHISKER_Y}
              />
            );
          })
        : null}
    </svg>
  );
}

/** Props of the four-way stacked distribution bar (see component doc). */
export interface FourWayDistributionBarProps {
  /**
   * Four map-outcome probabilities in fixed index order `[A-regulation,
   * A-OT, B-OT, B-regulation]` (positional — never re-sorted). Wire
   * source: `PerMap.probabilities` (a length-4 vector in OUTCOME_LABELS
   * order, presented as a tuple per the primitive-shaped-props contract).
   */
  probabilities: [number, number, number, number];
  /**
   * Lower epistemic-interval endpoints in the same fixed index order, or
   * null when intervals were not computed. Wire source:
   * `PerMap.interval_low`. Null suppresses all whiskers (nullable means
   * "not computed", never zero).
   */
  intervalLow?: [number, number, number, number] | null;
  /**
   * Upper epistemic-interval endpoints in the same fixed index order, or
   * null alongside `intervalLow`. Wire source: `PerMap.interval_high`.
   */
  intervalHigh?: [number, number, number, number] | null;
  /**
   * Visible label for team A's segments and its share of the <title>
   * breakdown. Pass a short display name; long names that cannot fit a
   * segment are shown only in <title>. Defaults to "A".
   */
  teamALabel?: string;
  /**
   * Visible label for team B's segments and its share of the <title>
   * breakdown. Pass a short display name. Defaults to "B".
   */
  teamBLabel?: string;
}
