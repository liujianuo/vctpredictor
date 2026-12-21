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
 * `VetoSensitivityIndicator`, `EmptyState`, and the pure `favouriteSide` /
 * `vetoSensitivityLevel` helpers — are deliberately NOT re-exported here.
 * Nothing outside this directory needs them yet (P13a will own row
 * expansion and can promote what it needs then), so keeping them
 * file-private avoids freezing contracts this milestone does not exercise.
 * The component tests import them directly from their files, matching the
 * P10 test convention.
 */

export { FixtureList, type FixtureListProps } from "./FixtureList";
export {
  FixtureTimestamp,
  type FixtureTimestampFormat,
  type FixtureTimestampProps,
} from "./FixtureTimestamp";
