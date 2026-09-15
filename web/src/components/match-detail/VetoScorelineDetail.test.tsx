// @vitest-environment happy-dom
// VetoScorelineDetail.test.tsx — P13b DOM tests for a ranked veto's own
// scoreline distribution (plan item 4).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual. Fixture values are read from the committed P7b corpus.
//
// Pins: one bar per scoreline label from the real fixture, and NO band
// overlay (decision 7 — a ranked veto has no `veto_sensitivity`).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import {
  VETO_SCORELINE_LABEL,
  VetoScorelineDetail,
} from "./VetoScorelineDetail";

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

const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];
const DEV_VETO = DEV_FIXTURE.top_vetos[0];

describe("VetoScorelineDetail — real fixture veto", () => {
  it("renders one bar and one label per scoreline, with the section label", () => {
    expect(DEV_VETO.series_probabilities.length).toBe(4);
    expect(DEV_FIXTURE.scoreline_labels).toEqual(["2-0", "2-1", "1-2", "0-2"]);

    const { container } = render(
      <VetoScorelineDetail
        probabilities={DEV_VETO.series_probabilities}
        labels={DEV_FIXTURE.scoreline_labels}
      />,
    );

    expect(container.querySelectorAll("rect").length).toBe(4);
    const text = container.textContent ?? "";
    for (const label of DEV_FIXTURE.scoreline_labels) {
      expect(text).toContain(label);
    }
    expect(text).toContain(VETO_SCORELINE_LABEL);
  });

  it("renders no band overlay (no fill-opacity rect, no spread <title>)", () => {
    const { container } = render(
      <VetoScorelineDetail
        probabilities={DEV_VETO.series_probabilities}
        labels={DEV_FIXTURE.scoreline_labels}
      />,
    );
    // BandExtent is the only primitive that emits `fill-opacity` or a
    // "spread lo–hi" <title>; neither may appear here.
    expect(container.querySelectorAll("[fill-opacity]").length).toBe(0);
    const spreadTitles = Array.from(container.querySelectorAll("title")).filter(
      (title) => (title.textContent ?? "").startsWith("spread "),
    );
    expect(spreadTitles.length).toBe(0);
  });
});
