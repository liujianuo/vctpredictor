/*
 * index.ts — barrel for the P11 fixture-list screen components (roadmap P11).
 *
 * Exports `FixtureList` (and its prop type) — the single list component
 * `page.tsx` consumes — plus `FixtureTimestamp` (and its prop type), which
 * the P15b match detail page reuses for the scheduled-time metadata line
 * (decision 10). The barrel mirrors the P10 `charts/index.ts` pattern of a
 * single import site for a subtree's public surface.
 *
 * The internal-only pieces — `FixtureRow`, `FavouriteBadge`,
 * `EmptyState`, and the pure `favouriteSide` helper — are deliberately
 * NOT re-exported here. The v7 `DataBackingBadge` and
 * `VetoImpactIndicator` ARE exported because the match detail page and
 * result detail view compose them outside this directory. The component
 * tests import internal pieces directly from their files, matching the
 * P10 test convention.
 */

export { FixtureList, type FixtureListProps } from "./FixtureList";
export {
  FixtureTimestamp,
  type FixtureTimestampFormat,
  type FixtureTimestampProps,
} from "./FixtureTimestamp";
export {
  DataBackingBadge,
  type DataBackingBadgeProps,
} from "./DataBackingBadge";
export {
  VetoImpactIndicator,
  type VetoImpactIndicatorProps,
} from "./VetoImpactIndicator";
