import { readFileSync } from "node:fs";
import path from "node:path";

import {
  ArtifactLoadError,
  ArtifactSourceError,
  ArtifactValidationError,
  getArtifact,
} from "./loadArtifact";
import { driftGuardArtifact } from "./type-drift-guard";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Path of the committed placeholder artifact, relative to web/ (the cwd
// from which `npm test` runs).
const BUNDLED_PATH = path.join(
  process.cwd(),
  "src",
  "data",
  "placeholder-artifact.json",
);

beforeEach(() => {
  // Deterministic environment for every test: bundled source explicitly,
  // no http URL or path override left over from a previous test.
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_DATA_URL;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  vi.unstubAllGlobals();
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_DATA_URL;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("getArtifact — bundled source (default path)", () => {
  // Loads the committed bundled artifact through the module's single entry
  // point and asserts typed fields known from the committed P7b
  // dev_artifact-derived fixture (not a tautological "it returned
  // something" assertion).
  it("loads and validates the committed bundled artifact with known fields", async () => {
    const artifact = await getArtifact();

    // Top-level fixed literals of the committed fixture.
    expect(artifact.dataset_version).toBe("v1");
    expect(artifact.model_version).toBe("unstamped");
    expect(artifact.generated_at).toBe("2026-09-01T00:00:00");
    expect(artifact.intervals_present).toBe(true);
    expect(artifact.knobs).toEqual({
      n_samples: 30,
      seed: 2026,
      ci_level: 0.9,
      top_n: 10,
    });
    expect(artifact.fixtures).toHaveLength(4);
    expect(artifact.display_levels).toEqual({
      data_backing: { limited_below_maps: 20 },
      veto_impact: { moderate_from: 0.02, high_from: 0.03 },
    });
    for (const fixture of artifact.fixtures) {
      expect(["low", "moderate", "high"]).toContain(fixture.veto_impact);
      expect(fixture.data_backing === null ||
        ["solid", "limited", "no_history"].includes(
          fixture.data_backing.level,
        )).toBe(true);
    }
    for (const record of artifact.results) {
      if (record.forecast !== null) {
        expect(["low", "moderate", "high"]).toContain(
          record.forecast.veto_impact,
        );
      }
    }

    // Fixture-shape assertions that survive fixture-list reordering: the
    // committed fixture corpus uses the fixed literal team names
    // "Team Alpha"/"Team Bravo", and every fixture must carry the
    // schema-constrained best_of/outcome_order invariants.
    const teamNames = artifact.fixtures.flatMap((f) => [
      f.team_a.name,
      f.team_b.name,
    ]);
    expect(teamNames).toContain("Team Alpha");
    expect(teamNames).toContain("Team Bravo");
    // P39b: every placeholder team carries lowercase hex theme colours.
    const hexPair = /^#[0-9a-f]{6}$/;
    for (const fixture of artifact.fixtures) {
      for (const team of [fixture.team_a, fixture.team_b]) {
        expect(team.color).not.toBeNull();
        expect(team.color?.light).toMatch(hexPair);
        expect(team.color?.dark).toMatch(hexPair);
      }
    }
    for (const record of artifact.results) {
      for (const team of [record.team_a, record.team_b]) {
        expect(team.color?.light).toMatch(hexPair);
        expect(team.color?.dark).toMatch(hexPair);
      }
    }
    for (const fixture of artifact.fixtures) {
      expect(fixture.outcome_order).toHaveLength(fixture.best_of_int + 1);
      expect(fixture.overall.series_probabilities).toHaveLength(
        fixture.best_of_int + 1,
      );
      for (const ranked of fixture.top_vetos) {
        expect(ranked.actions).toHaveLength(7);
        expect(ranked.series_probabilities).toHaveLength(
          fixture.best_of_int + 1,
        );
      }
      expect(typeof fixture.overall.p_a_wins_series).toBe("number");
    }
  });

  // The committed bundled artifact on disk and the JSON value the
  // compile-time drift guard wraps must agree (guards against the guard
  // file silently importing a stale/deleted file).
  it("drift-guard JSON value matches the committed file on disk", async () => {
    const onDisk = JSON.parse(readFileSync(BUNDLED_PATH, "utf8")) as {
      dataset_version: string;
    };
    expect(driftGuardArtifact.dataset_version).toBe(onDisk.dataset_version);
    expect(driftGuardArtifact.dataset_version).toBe("v1");
  });

  // The placeholder must stay byte-identical to the P7b dev_artifact
  // fixture so `npm run build` (placeholder) and `npm run build:live`
  // (real export) exercise the same corpus shape.
  it("placeholder artifact is byte-identical to dev_artifact.json", () => {
    const placeholder = readFileSync(BUNDLED_PATH, "utf8");
    const dev = readFileSync(
      path.join(
        process.cwd(),
        "..",
        "tests",
        "fixtures",
        "presentation",
        "dev_artifact.json",
      ),
      "utf8",
    );
    expect(placeholder).toBe(dev);
  });

  // A missing bundled file must surface as ArtifactLoadError carrying the
  // resolved path (the loud build-time failure mode for a missing
  // artifact), not as a partial value or a bare ENOENT.
  it("throws ArtifactLoadError with the path when the bundled file is missing", async () => {
    const cwdSpy = vi.spyOn(process, "cwd").mockReturnValue("/nonexistent/web");
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(getArtifact()).rejects.toThrow(
      /Failed to read bundled presentation artifact at .*placeholder-artifact\.json/,
    );
    cwdSpy.mockRestore();
  });
});

describe("getArtifact — bundled source (PRESENTATION_ARTIFACT_PATH override)", () => {
  // A non-empty override is resolved against process.cwd() (web/) and
  // read in place of the committed default, so a build can target another
  // committed corpus fixture without overwriting the tracked file.
  it("reads the overridden artifact when PRESENTATION_ARTIFACT_PATH is set", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/edge_off_season.json";
    const artifact = await getArtifact();
    expect(artifact.fixtures).toHaveLength(0);
    expect(artifact.intervals_present).toBe(false);
  });

  // A missing override path must surface as ArtifactLoadError naming the
  // resolved override path, never a bare ENOENT or a fallback to the
  // default file.
  it("throws ArtifactLoadError naming the override when the override path is missing", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/does_not_exist.json";
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(getArtifact()).rejects.toThrow(/does_not_exist\.json/);
  });

  // An empty-string override is treated as unset: the committed default
  // file is read unchanged (its dataset_version and fixture count are the
  // fixed literals of the committed dev artifact).
  it("falls back to the default path for an empty-string override", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH = "";
    const artifact = await getArtifact();
    expect(artifact.dataset_version).toBe("v1");
    expect(artifact.fixtures).toHaveLength(4);
  });
});

describe("getArtifact — http source (P28 runtime path)", () => {
  const TEST_URL = "https://artifact.example.invalid/predictions.json";

  beforeEach(() => {
    process.env.PRESENTATION_DATA_SOURCE = "http";
    process.env.PRESENTATION_DATA_URL = TEST_URL;
  });

  // A rejected fetch (network failure) must reject the whole promise with
  // ArtifactLoadError carrying the URL — never partial data.
  it("throws ArtifactLoadError when fetch rejects (network failure)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("fetch failed")),
    );
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(getArtifact()).rejects.toThrow(
      /Failed to fetch presentation artifact from https:\/\/artifact\.example\.invalid\/predictions\.json/,
    );
  });

  // A non-2xx response must reject with ArtifactLoadError including the
  // HTTP status.
  it("throws ArtifactLoadError on a non-ok HTTP response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: false,
        status: 503,
        statusText: "Service Unavailable",
        json: vi.fn(),
      }),
    );
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(getArtifact()).rejects.toThrow(/HTTP 503/);
  });

  // A response body that is not JSON must reject with ArtifactLoadError
  // (it cannot even be parsed, let alone validated).
  it("throws ArtifactLoadError when the response body is not valid JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: vi.fn().mockRejectedValue(new SyntaxError("Unexpected token")),
      }),
    );
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactLoadError);
    await expect(getArtifact()).rejects.toThrow(/not valid JSON/);
  });

  // A schema-invalid body must reject with ArtifactValidationError naming
  // the source URL — never render as a partial/valid artifact.
  it("throws ArtifactValidationError on a schema-invalid response body", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: vi.fn().mockResolvedValue({ not: "an artifact" }),
      }),
    );
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactValidationError);
    await expect(getArtifact()).rejects.toThrow(
      /Presentation artifact from https:\/\/artifact\.example\.invalid\/predictions\.json failed schema validation/,
    );
  });
});

describe("getArtifact — source misconfiguration", () => {
  // http mode without PRESENTATION_DATA_URL must fail loudly rather than
  // silently fetch nothing.
  it("throws ArtifactSourceError when http mode lacks PRESENTATION_DATA_URL", async () => {
    process.env.PRESENTATION_DATA_SOURCE = "http";
    delete process.env.PRESENTATION_DATA_URL;
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactSourceError);
    await expect(getArtifact()).rejects.toThrow(/PRESENTATION_DATA_URL/);
  });

  // An unknown source value must not silently fall back to the default.
  it("throws ArtifactSourceError on an unknown PRESENTATION_DATA_SOURCE", async () => {
    process.env.PRESENTATION_DATA_SOURCE = "s3";
    await expect(getArtifact()).rejects.toBeInstanceOf(ArtifactSourceError);
    await expect(getArtifact()).rejects.toThrow(
      /PRESENTATION_DATA_SOURCE must be "bundled" or "http", got "s3"/,
    );
  });
});
