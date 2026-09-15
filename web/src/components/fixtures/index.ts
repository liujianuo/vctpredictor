/*
 * index.ts — barrel for the P11 fixture-list screen components (roadmap P11).
 *
 * Exports ONLY `FixtureList` and its prop type: that is the single component
 * `page.tsx` consumes, mirroring the P10 `charts/index.ts` pattern of a
 * single import site for a subtree's public surface.
 *
 * The internal-only pieces — `FixtureRow`, `FixtureTimestamp`,
 * `FavouriteBadge`, `VetoSensitivityIndicator`, `EmptyState`, and the pure
 * `favouriteSide` / `vetoSensitivityLevel` helpers — are deliberately NOT
 * re-exported here. Nothing outside this directory needs them yet (P13a will
 * own row expansion and can promote what it needs then), so keeping them
 * file-private avoids freezing contracts this milestone does not exercise.
 * The component tests import them directly from their files, matching the
 * P10 test convention.
 */

export { FixtureList, type FixtureListProps } from "./FixtureList";
