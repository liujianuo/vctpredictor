import { readFileSync } from "node:fs";
import path from "node:path";

import Ajv, { type ValidateFunction } from "ajv";
import { describe, expect, it } from "vitest";

// This test file intentionally builds its OWN Ajv instance rather than
// importing the module's (private) validator: it verifies the canonical
// schema file is loadable/compilable by ajv independently of the data
// module's wiring (plan checklist #10's schema smoke test), then verifies
// the committed bundled artifact validates against that independently
// compiled validator.

// The canonical wire schema, read in place from the repo root (decision
// Q2: no copy under web/). cwd is web/ when `npm test` runs.
const SCHEMA_PATH = path.join(
  process.cwd(),
  "..",
  "presentation",
  "contract.schema.json",
);

// The committed placeholder artifact that web/ actually reads at build
// time (a byte-identical copy of the P7b dev_artifact.json fixture).
const ARTIFACT_PATH = path.join(
  process.cwd(),
  "src",
  "data",
  "placeholder-artifact.json",
);

function compileCanonicalSchema(): ValidateFunction<unknown> {
  // JSON.parse is safe on our own committed schema. (Its `any` return is
  // deliberately not annotated: ajv.compile accepts it directly, and this
  // mirrors the data module's own schema read in loadArtifact.ts.)
  // strictTypes: false silences ajv's strict-mode warnings about the
  // canonical schema's if/then subschemas omitting sibling `type`
  // keywords (spec-legal; ajv merely cannot verify keyword applicability).
  // Data validation is unaffected — only definition-style warnings are
  // suppressed; other strict checks (unknown keywords, $ref resolution)
  // stay enabled.
  const schemaObject = JSON.parse(readFileSync(SCHEMA_PATH, "utf8"));
  const ajv = new Ajv({ allErrors: true, strictTypes: false });
  return ajv.compile(schemaObject);
}

describe("canonical wire schema (presentation/contract.schema.json)", () => {
  // A schema edit that breaks draft-07 compliance or internal $ref
  // resolution must fail here, in the frontend gate, rather than only
  // surfacing as a runtime-only ajv error at next build time.
  it("loads and compiles without error (draft-07 + $ref resolution intact)", () => {
    expect(() => compileCanonicalSchema()).not.toThrow();
  });

  // The committed bundled artifact must validate against the canonical
  // schema compiled independently of the data module. This doubles as a
  // check that the P7b-derived copy did not drift from the schema.
  it("accepts the committed bundled artifact", () => {
    const validate = compileCanonicalSchema();
    const artifact = JSON.parse(readFileSync(ARTIFACT_PATH, "utf8")) as unknown;
    expect(validate(artifact)).toBe(true);
  });

  // Sanity that the validator is actually exercising the schema (catches a
  // validator that vacuously accepts everything).
  it("rejects a malformed payload", () => {
    const validate = compileCanonicalSchema();
    expect(validate({ dataset_version: "v1" })).toBe(false);
    expect(validate([])).toBe(false);
    expect(validate(null)).toBe(false);
  });
});


interface MutableTeam {
  [key: string]: unknown;
  color?: unknown;
  logo?: unknown;
}

interface MutableRecord {
  team_a: MutableTeam;
  team_b: MutableTeam;
}

interface MutableArtifact {
  fixtures: MutableRecord[];
  results: MutableRecord[];
}

function clonePlaceholderArtifact(): MutableArtifact {
  // Parse a fresh mutable copy of the committed placeholder for the
  // negative schema cases below.
  return JSON.parse(
    readFileSync(ARTIFACT_PATH, "utf8"),
  ) as MutableArtifact;
}

describe("Team identity schema rules (contract v5)", () => {
  // A Team missing the required-nullable color key is rejected.
  it("rejects a team missing color", () => {
    const validate = compileCanonicalSchema();
    const artifact = clonePlaceholderArtifact();
    delete artifact.fixtures[0].team_a.color;
    expect(validate(artifact)).toBe(false);
  });

  // TeamColor hexes must be lowercase #rrggbb.
  it("rejects an uppercase TeamColor hex", () => {
    const validate = compileCanonicalSchema();
    const artifact = clonePlaceholderArtifact();
    artifact.fixtures[0].team_a.color = {
      light: "#CE0037",
      dark: "#e7003e",
    };
    expect(validate(artifact)).toBe(false);
  });

  // logo must be a /logos/<digits>.png site path.
  it("rejects a logo outside /logos/", () => {
    const validate = compileCanonicalSchema();
    for (const badLogo of [
      "https://example.com/logos/1.png",
      "logos/1.png",
      "/logos/../x.png",
    ]) {
      const artifact = clonePlaceholderArtifact();
      artifact.fixtures[0].team_a.logo = badLogo;
      expect(validate(artifact)).toBe(false);
    }
  });
});
