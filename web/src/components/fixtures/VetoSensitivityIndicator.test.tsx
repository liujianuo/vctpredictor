// @vitest-environment happy-dom
// VetoSensitivityIndicator.test.tsx — P11 DOM tests for the compact
// veto-sensitivity indicator (plan items 3, 9, 10).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts (jsdom exceeds vitest's worker-start budget here).
// Assertions are structural/textual, never pixel snapshots.
//
// Data note: every committed fixture has mean_band_width exactly 0.2, so the
// real-value test below can only pin the "moderate" band; the low/high bands
// are covered with synthetic values (the plan explicitly records that no
// calibration against real variance is possible yet).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import {
  VetoSensitivityIndicator,
  vetoSensitivityLevel,
} from "./VetoSensitivityIndicator";

/** One fixture, narrowed to the fields these tests read. */
interface JsonFixture {
  overall: { veto_sensitivity: { mean_band_width: number } };
}

/** The artifact root, narrowed to the fields these tests read. */
interface JsonArtifact {
  fixtures: JsonFixture[];
}

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from).
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact narrowed to the fields these tests read.
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content.
 */
function readFixture(fileName: string): JsonArtifact {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as JsonArtifact;
}

const DEV = readFixture("dev_artifact.json");

describe("vetoSensitivityLevel — provisional thresholds", () => {
  it("classifies the three bands and treats non-finite input as moderate", () => {
    expect(vetoSensitivityLevel(0.1)).toBe("low");
    expect(vetoSensitivityLevel(0.2)).toBe("moderate");
    expect(vetoSensitivityLevel(0.5)).toBe("high");
    // Boundary values: 0.15 is the first moderate value, 0.35 first high.
    expect(vetoSensitivityLevel(0.15)).toBe("moderate");
    expect(vetoSensitivityLevel(0.35)).toBe("high");
    expect(vetoSensitivityLevel(Number.NaN)).toBe("moderate");
  });
});

describe("VetoSensitivityIndicator — glyph + accessibility", () => {
  // Primary channel: fill width tracks the scalar; second channel: the level
  // word; assistive tech: the raw value in the aria-label (never title-only).
  it("renders a fill proportional to mean_band_width with an aria-label", () => {
    const { container } = render(
      <VetoSensitivityIndicator meanBandWidth={0.2} />,
    );
    const glyph = container.querySelector('[role="img"]');
    expect(glyph).not.toBeNull();
    expect(glyph?.getAttribute("aria-label")).toBe(
      "Veto sensitivity: moderate, mean band width 0.20",
    );
    const fill = glyph?.querySelector("span");
    expect(fill?.getAttribute("style")).toContain("width: 20%");
    expect(container.textContent).toContain("moderate");
  });

  it("clamps out-of-domain values for the fill width", () => {
    const over = render(<VetoSensitivityIndicator meanBandWidth={1.8} />);
    expect(
      over.container
        .querySelector('[role="img"] span')
        ?.getAttribute("style"),
    ).toContain("width: 100%");
    const under = render(<VetoSensitivityIndicator meanBandWidth={-0.5} />);
    expect(
      under.container
        .querySelector('[role="img"] span')
        ?.getAttribute("style"),
    ).toContain("width: 0%");
  });

  it("labels the low and high bands", () => {
    const low = render(<VetoSensitivityIndicator meanBandWidth={0.05} />);
    expect(low.container.querySelector('[role="img"]')?.getAttribute("aria-label")).toBe(
      "Veto sensitivity: low, mean band width 0.05",
    );
    const high = render(<VetoSensitivityIndicator meanBandWidth={0.6} />);
    expect(high.container.querySelector('[role="img"]')?.getAttribute("aria-label")).toBe(
      "Veto sensitivity: high, mean band width 0.60",
    );
  });

  // Real corpus value: dev_artifact's mean_band_width is 0.2 everywhere, so
  // this is the only band the committed data can validate.
  it("renders the real dev_artifact mean_band_width as moderate", () => {
    const meanBandWidth = DEV.fixtures[0].overall.veto_sensitivity.mean_band_width;
    expect(meanBandWidth).toBe(0.2);
    const { container } = render(
      <VetoSensitivityIndicator meanBandWidth={meanBandWidth} />,
    );
    const label = container
      .querySelector('[role="img"]')
      ?.getAttribute("aria-label");
    expect(label).toContain("0.20");
    expect(label).toContain("moderate");
  });
});
