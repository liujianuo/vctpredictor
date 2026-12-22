/*
 * index.ts — barrel for the P10 SVG chart primitives (roadmap P10).
 *
 * P11–P14 import the four public components and their prop types from
 * `@/components/charts` (single import site), never from the individual
 * files. `svgSupport.tsx`'s internal geometry/hatch support stays private;
 * only its display-formatting helpers are re-exported here so match-detail
 * components share one percentage-rounding rule.
 */

export {
  FourWayDistributionBar,
  type FourWayDistributionBarProps,
} from "./FourWayDistributionBar";
export {
  ScorelineDistributionBar,
  type ScorelineDistributionBarProps,
} from "./ScorelineDistributionBar";
export { BandExtent, type BandExtentProps } from "./BandExtent";
export {
  IntervalWhiskers,
  type IntervalWhiskersProps,
} from "./IntervalWhiskers";
export {
  formatPercentRange,
  formatPercentWithRange,
  pct,
  percentRangeBounds,
} from "./svgSupport";
