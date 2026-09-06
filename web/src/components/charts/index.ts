/*
 * index.ts — barrel for the P10 SVG chart primitives (roadmap P10).
 *
 * P11–P14 import the four public components and their prop types from
 * `@/components/charts` (single import site), never from the individual
 * files. `svgSupport.tsx` is deliberately NOT re-exported here: it is
 * shared internal support (hatch pattern def, geometry constants, numeric
 * helpers) with no standalone consumer-facing contract of its own.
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
