// @vitest-environment happy-dom
// RankedVetoDetail.test.tsx — P13b DOM tests for the expanded per-veto detail
// container (plan item 5).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual. Fixture values are read from the committed P7b corpus.
//
// Pins: the three sections render in §7.2's prose order (sequence → per-map →
// scoreline) against a real veto, and the empty-per_map (`dev_artifact`)
// shape still renders the sequence and scoreline around the fallback.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import { EMPTY_PER_MAP_NOTE } from "./VetoPerMapDetail";
import { RankedVetoDetail } from "./RankedVetoDetail";
import { VETO_SCORELINE_LABEL } from "./VetoScorelineDetail";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact`.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact` (values come from the
 *   committed file).
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content — a broken fixture must
 *   fail these tests loudly.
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

const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];
const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];

describe("RankedVetoDetail — populated veto (edge_low_coverage)", () => {
  it("renders sequence, per-map and scoreline sections in that DOM order", () => {
    const veto = LOW_FIXTURE.top_vetos[0];
    const { container } = render(
      <RankedVetoDetail
        veto={veto}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        scorelineLabels={LOW_FIXTURE.scoreline_labels}
      />,
    );

    // One real <ol> for the sequence, one per-map row <li> plus its four
    // [data-map-outcome] lines, one <figure> for the scoreline chart.
    expect(container.querySelectorAll("ol").length).toBe(1);
    expect(container.querySelectorAll("ol li").length).toBe(7);
    const mapRows = Array.from(container.querySelectorAll("ul li")).filter(
      (li) => !li.hasAttribute("data-map-outcome"),
    );
    expect(mapRows.length).toBe(1);
    expect(container.querySelectorAll("[data-map-outcome]").length).toBe(4);
    expect(container.querySelectorAll("figure").length).toBe(1);

    const text = container.textContent ?? "";
    const sequenceIndex = text.indexOf("Team A bans Ascent.");
    const perMapIndex = text.indexOf("Lotus — 6 prior maps");
    const scorelineIndex = text.indexOf(VETO_SCORELINE_LABEL);
    expect(sequenceIndex).toBeGreaterThanOrEqual(0);
    expect(perMapIndex).toBeGreaterThan(sequenceIndex);
    expect(scorelineIndex).toBeGreaterThan(perMapIndex);
  });
});

describe("RankedVetoDetail — empty per_map (dev_artifact)", () => {
  it("renders the fallback between the sequence and the scoreline section", () => {
    const veto = DEV_FIXTURE.top_vetos[0];
    expect(veto.per_map).toEqual([]);
    const { container } = render(
      <RankedVetoDetail
        veto={veto}
        teamAName={DEV_FIXTURE.team_a.name}
        teamBName={DEV_FIXTURE.team_b.name}
        scorelineLabels={DEV_FIXTURE.scoreline_labels}
      />,
    );

    const text = container.textContent ?? "";
    expect(container.querySelectorAll("ol li").length).toBe(7);
    expect(text).toContain("Team Alpha bans Ascent.");
    expect(text).toContain(EMPTY_PER_MAP_NOTE);
    expect(text).toContain(VETO_SCORELINE_LABEL);
    expect(
      text.indexOf(EMPTY_PER_MAP_NOTE) >
        text.indexOf("Team Alpha bans Ascent."),
    ).toBe(true);
    expect(
      text.indexOf(VETO_SCORELINE_LABEL) > text.indexOf(EMPTY_PER_MAP_NOTE),
    ).toBe(true);
  });
});
