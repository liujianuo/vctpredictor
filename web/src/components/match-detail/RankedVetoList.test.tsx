// @vitest-environment happy-dom
// RankedVetoList.test.tsx — P13a/P13b DOM tests for the ranked veto list
// container: list semantics, the two roadmap-named fixtures, and the
// Arrow/Home/End roving-focus mechanic (P13a plan item 2; P13b plan item 8
// adds the threaded `scorelineLabels` prop to every call site).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts. Assertions are structural/textual, never pixel
// snapshots. Fixture JSON is read from the committed P7b corpus via a
// relative path from web/ — never hand-copied.
//
// Keyboard note: movement tests dispatch `fireEvent.keyDown` from the focused
// toggle (assumption 13, no @testing-library/user-event). The container
// imports through the barrel (`./index`) exactly as a future match-detail page
// will, matching `OverallResultPanel.test.tsx`.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { fireEvent, render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import { RankedVetoList } from "./index";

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

const UNA = readArtifact("edge_unanimous_favourite.json");
const UNA_FIXTURE = UNA.fixtures[0];
const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];

/**
 * Returns the rendered toggle buttons for the list in document order.
 *
 * @param container - The rendered list's container element (each row renders
 *   exactly one toggle `<button>`).
 * @returns The toggle buttons in the DOM order `querySelectorAll` reports,
 *   which is also rank order.
 * @throws Nothing — `querySelectorAll` returns an empty list when there are
 *   no buttons rather than throwing.
 */
function toggleButtons(container: HTMLElement): HTMLButtonElement[] {
  return Array.from(container.querySelectorAll("button"));
}

/**
 * Returns only the list's top-level row `<li>` elements, excluding the
 * `<li>`s nested inside each row's expanded P13b detail (the seven-step
 * `<ol>` and the per-map `<ul>`).
 *
 * @param container - The rendered list's container element.
 * @returns The direct `<li>` children of the root `<ol>` in document order,
 *   or an empty array when the root list is missing.
 * @throws Nothing.
 */
function topLevelRows(container: HTMLElement): HTMLElement[] {
  const list = container.querySelector("ol");
  if (list === null) {
    return [];
  }
  return Array.from(list.children).filter(
    (child): child is HTMLElement => child.tagName === "LI",
  );
}

describe("RankedVetoList — edge_unanimous_favourite (ten rows, no flips)", () => {
  it("renders an <ol> of ten rows in rank order and no flip indicator", () => {
    const { container } = render(
      <RankedVetoList
        vetos={UNA_FIXTURE.top_vetos}
        teamAName={UNA_FIXTURE.team_a.name}
        teamBName={UNA_FIXTURE.team_b.name}
        scorelineLabels={UNA_FIXTURE.scoreline_labels}
      />,
    );
    expect(UNA_FIXTURE.top_vetos.length).toBe(10);
    // Exactly one top-level list; the expanded detail's nested lists live
    // inside each row.
    expect(container.children.length).toBe(1);
    expect(container.firstElementChild?.tagName).toBe("OL");
    const rows = topLevelRows(container);
    expect(rows.length).toBe(10);
    // Rank order 1..10, keyed by veto.rank (already 1-based).
    expect(
      rows.map((row) => row.textContent?.match(/Rank (\d+)/)?.[1] ?? null),
    ).toEqual(["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]);
    expect(container.textContent ?? "").not.toContain("Flips the favourite");
    // Exactly ten toggles, one per row.
    expect(toggleButtons(container).length).toBe(10);
  });
});

describe("RankedVetoList — edge_low_coverage (two rows, one flip)", () => {
  it("renders two rows and exactly one flip indicator naming team B", () => {
    const { container } = render(
      <RankedVetoList
        vetos={LOW_FIXTURE.top_vetos}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        scorelineLabels={LOW_FIXTURE.scoreline_labels}
      />,
    );
    expect(topLevelRows(container).length).toBe(2);
    // Rank 2 is the flipper (p_a 0.35 -> team B at 65%); rank 1 does not flip.
    expect(LOW_FIXTURE.top_vetos[1].favorite_flips).toBe(true);
    expect(LOW_FIXTURE.top_vetos[1].p_a_wins_series).toBe(0.35);
    const indicators = container.querySelectorAll(".text-accent");
    expect(indicators.length).toBe(1);
    expect(indicators[0].textContent).toContain("Flips the favourite");
    expect(indicators[0].textContent).toContain("Team B");
    expect(indicators[0].textContent).not.toContain("Team A");
  });
});

describe("RankedVetoList — roving keyboard traversal", () => {
  // ArrowDown/ArrowUp move between toggles and wrap at both ends.
  it("moves focus with ArrowDown and wraps from the last row to the first", () => {
    const { container } = render(
      <RankedVetoList
        vetos={UNA_FIXTURE.top_vetos}
        teamAName={UNA_FIXTURE.team_a.name}
        teamBName={UNA_FIXTURE.team_b.name}
        scorelineLabels={UNA_FIXTURE.scoreline_labels}
      />,
    );
    const buttons = toggleButtons(container);
    buttons[0].focus();
    fireEvent.keyDown(buttons[0], { key: "ArrowDown" });
    expect(document.activeElement).toBe(buttons[1]);

    buttons[9].focus();
    fireEvent.keyDown(buttons[9], { key: "ArrowDown" });
    expect(document.activeElement).toBe(buttons[0]);
  });

  it("moves focus with ArrowUp and wraps from the first row to the last", () => {
    const { container } = render(
      <RankedVetoList
        vetos={UNA_FIXTURE.top_vetos}
        teamAName={UNA_FIXTURE.team_a.name}
        teamBName={UNA_FIXTURE.team_b.name}
        scorelineLabels={UNA_FIXTURE.scoreline_labels}
      />,
    );
    const buttons = toggleButtons(container);
    buttons[0].focus();
    fireEvent.keyDown(buttons[0], { key: "ArrowUp" });
    expect(document.activeElement).toBe(buttons[9]);
  });

  it("moves focus with Home and End", () => {
    const { container } = render(
      <RankedVetoList
        vetos={UNA_FIXTURE.top_vetos}
        teamAName={UNA_FIXTURE.team_a.name}
        teamBName={UNA_FIXTURE.team_b.name}
        scorelineLabels={UNA_FIXTURE.scoreline_labels}
      />,
    );
    const buttons = toggleButtons(container);
    buttons[4].focus();
    fireEvent.keyDown(buttons[4], { key: "Home" });
    expect(document.activeElement).toBe(buttons[0]);

    fireEvent.keyDown(buttons[0], { key: "End" });
    expect(document.activeElement).toBe(buttons[9]);
  });

  // Regression guard (assumption 7): no roving tabindex is introduced, so all
  // ten toggles stay in the default Tab sequence in document order.
  it("keeps all ten toggles natively tabbable in document order", () => {
    const { container } = render(
      <RankedVetoList
        vetos={UNA_FIXTURE.top_vetos}
        teamAName={UNA_FIXTURE.team_a.name}
        teamBName={UNA_FIXTURE.team_b.name}
        scorelineLabels={UNA_FIXTURE.scoreline_labels}
      />,
    );
    const buttons = toggleButtons(container);
    expect(buttons.length).toBe(10);
    for (const [index, button] of buttons.entries()) {
      expect(button.tagName).toBe("BUTTON");
      expect(button.getAttribute("tabindex")).toBeNull();
      expect(button.tabIndex).toBe(0);
      // Document order matches rank order (querySelectorAll is document order).
      expect(button.closest("li")?.textContent).toContain(`Rank ${index + 1}`);
    }
  });
});

describe("RankedVetoList — defensive empty listing", () => {
  it("renders an empty <ol> for an empty top_vetos array", () => {
    const { container } = render(
      <RankedVetoList
        vetos={[]}
        teamAName="Team A"
        teamBName="Team B"
        scorelineLabels={[]}
      />,
    );
    const list = container.querySelector("ol");
    expect(list).not.toBeNull();
    expect(list?.querySelectorAll("li").length).toBe(0);
  });
});
