// @vitest-environment happy-dom
// MapOutcomeList.test.tsx — P46 DOM tests for the visible per-map outcome
// percentages and ranges (plan#B9). Fixture values come from the committed
// dev_artifact corpus; the expected strings are checked by hand against the
// D3 outward-rounding rule.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, Fixture } from "@/data/loadArtifact";
import { formatPercentWithRange, pct } from "@/components/charts";

import { MapOutcomeList } from "./MapOutcomeList";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact`.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content.
 */
function readArtifact(fileName: string): Artifact {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as Artifact;
}

/** The dev fixture with Team Alpha / Team Bravo and Lotus/Split/Sunset. */
const DEV_FIXTURE: Fixture = readArtifact("dev_artifact.json").fixtures[0];

/**
 * Returns the visible label and value text of each rendered outcome item.
 *
 * @param container - The rendered container holding the list.
 * @returns One `{ label, value }` pair per `[data-map-outcome]` item, in
 *   DOM order.
 * @throws Nothing.
 */
function outcomeTexts(
  container: HTMLElement,
): Array<{ label: string; value: string }> {
  return Array.from(container.querySelectorAll("[data-map-outcome]")).map(
    (item) => ({
      label: item.children[0]?.textContent ?? "",
      value: item.children[1]?.textContent ?? "",
    }),
  );
}

describe("MapOutcomeList — dev Lotus with intervals", () => {
  // Team Alpha/Team Bravo Lotus: four items in wire order with the exact
  // outward-rounded range strings.
  it("renders four outcome lines in wire order with range text", () => {
    const lotus = DEV_FIXTURE.overall.per_map[0];
    expect(lotus.map_name).toBe("Lotus");
    const { container } = render(
      <MapOutcomeList
        probabilities={[0.5, 0.125, 0.125, 0.25]}
        intervalLow={[0.375, 0, 0, 0.125]}
        intervalHigh={[0.625, 0.25, 0.25, 0.375]}
        teamAName={DEV_FIXTURE.team_a.name}
        teamBName={DEV_FIXTURE.team_b.name}
      />,
    );
    const rows = outcomeTexts(container);
    expect(rows.length).toBe(4);
    expect(rows.map((row) => row.label)).toEqual([
      "Team Alpha in regulation",
      "Team Alpha in overtime",
      "Team Bravo in overtime",
      "Team Bravo in regulation",
    ]);
    expect(rows.map((row) => row.value)).toEqual([
      "50% (37–63%)",
      "13% (0–25%)",
      "13% (0–25%)",
      "25% (12–38%)",
    ]);
    // Each value's textContent equals the shared formatter exactly.
    const [p0, p1, p2, p3] = [0.5, 0.125, 0.125, 0.25];
    const [l0, l1, l2, l3] = [0.375, 0, 0, 0.125];
    const [h0, h1, h2, h3] = [0.625, 0.25, 0.25, 0.375];
    expect(rows[0].value).toBe(formatPercentWithRange(p0, l0, h0));
    expect(rows[1].value).toBe(formatPercentWithRange(p1, l1, h1));
    expect(rows[2].value).toBe(formatPercentWithRange(p2, l2, h2));
    expect(rows[3].value).toBe(formatPercentWithRange(p3, l3, h3));
    expect(
      container.querySelectorAll("[data-outcome-range]").length,
    ).toBe(4);
  });
});

describe("MapOutcomeList — dev Sunset with null intervals", () => {
  // Null intervals add nothing: point percentages only, no brackets.
  it("renders four point-only lines and no range spans", () => {
    const sunset = DEV_FIXTURE.overall.per_map[2];
    expect(sunset.map_name).toBe("Sunset");
    expect(sunset.interval_low).toBeNull();
    const { container } = render(
      <MapOutcomeList
        probabilities={[0.45, 0.15, 0.2, 0.2]}
        intervalLow={null}
        intervalHigh={null}
        teamAName={DEV_FIXTURE.team_a.name}
        teamBName={DEV_FIXTURE.team_b.name}
      />,
    );
    const rows = outcomeTexts(container);
    expect(rows.length).toBe(4);
    expect(rows.map((row) => row.value)).toEqual([
      "45%",
      "15%",
      "20%",
      "20%",
    ]);
    expect(container.querySelectorAll("[data-outcome-range]").length).toBe(0);
    expect(container.textContent ?? "").not.toContain("(");
  });
});

describe("MapOutcomeList — ordering", () => {
  // DOM order always equals input order, even for a non-monotonic vector.
  it("keeps wire order for a non-monotonic probability vector", () => {
    const probabilities: [number, number, number, number] = [
      0.05, 0.55, 0.3, 0.1,
    ];
    const { container } = render(
      <MapOutcomeList
        probabilities={probabilities}
        intervalLow={null}
        intervalHigh={null}
        teamAName="Alpha"
        teamBName="Bravo"
      />,
    );
    const rows = outcomeTexts(container);
    expect(rows.map((row) => row.label)).toEqual([
      "Alpha in regulation",
      "Alpha in overtime",
      "Bravo in overtime",
      "Bravo in regulation",
    ]);
    expect(rows.map((row) => row.value)).toEqual(
      probabilities.map((p) => pct(p)),
    );
  });
});
