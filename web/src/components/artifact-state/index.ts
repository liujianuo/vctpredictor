/*
 * index.ts — barrel for the P16 artifact-state subtree (roadmap P16).
 *
 * Exports ONLY the page-level server wrapper `ArtifactStateNotices` (and its
 * prop type), mirroring the P10/P11/P15 barrel convention of a single import
 * site for a subtree's public surface. The client leaf `StaleArtifactBanner`
 * and the pure `staleness.ts` helpers are deliberately NOT re-exported:
 * nothing outside this directory needs them, so their contracts are not
 * frozen yet. Their tests import them directly from their own files.
 */

export {
  ArtifactStateNotices,
  type ArtifactStateNoticesProps,
} from "./ArtifactStateNotices";
