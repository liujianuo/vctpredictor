import type { Artifact } from "./loadArtifact";
import bundledArtifactJson from "./placeholder-artifact.json";

/**
 * Compile-time schema-drift guard (plan Q1).
 *
 * The TypeScript `Artifact` type is hand-written (see the Q1 note in
 * `loadArtifact.ts` — json-schema-to-ts cannot resolve this schema's
 * internal `#/definitions/` refs). ajv is the real runtime gate, so the
 * TS type is an honest supertype of what ajv accepts; the danger this file
 * guards against is the TS type silently drifting away from the schema.
 *
 * `bundledArtifactJson` is the committed placeholder artifact
 * (`web/src/data/placeholder-artifact.json`, a byte-identical copy of the
 * P7b `tests/fixtures/presentation/dev_artifact.json`). Requiring it to be
 * assignable to `Artifact` here means a schema field rename that removes
 * or renames a REQUIRED field — and that is reflected in the regenerated
 * artifact but forgotten in the interfaces below — fails `tsc --noEmit`
 * (this file is type-checked by the `typecheck` script and CI) instead of
 * surfacing only as a runtime ajv error at `next build` time. Adding new
 * fields does not trip the guard (extra properties are permitted on
 * assignability), which is correct: the types are meant to be supertypes.
 *
 * The drift guard file is deliberately NOT imported by any page — it only
 * needs to exist in the TypeScript project so the compiler checks it.
 * Tests import it so the guard is also part of Vitest's module graph.
 */
export const driftGuardArtifact: Artifact = bundledArtifactJson;
