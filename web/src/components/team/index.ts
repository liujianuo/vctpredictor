/*
 * index.ts — barrel for the P40 team-mark components and colour plumbing.
 *
 * Exports the public surface consumed by other component trees and pages:
 * `TeamMark` (swatch + logo/monogram + name), `SideSwatch` (A/B sentence
 * swatch), `teamColorVars` / `teamScopeStyle` (inline custom-property
 * helpers) and `TEAM_SCOPE_CLASS`.
 */

export { TeamMark, type TeamMarkProps } from "./TeamMark";
export { SideSwatch, type SideSwatchProps } from "./SideSwatch";
export {
  TEAM_SCOPE_CLASS,
  teamColorVars,
  teamScopeStyle,
} from "./teamColors";
