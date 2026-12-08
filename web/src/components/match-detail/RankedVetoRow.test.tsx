// @vitest-environment happy-dom
// RankedVetoRow.test.tsx — P13a/P13b DOM tests for one ranked-veto row, its
// disclosure toggle, its expanded real-content panel and its Escape handling
// (P13a plan item 1; P13b plan item 8).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts (jsdom exceeds vitest's worker-start budget on this
// WSL/drvfs filesystem). Assertions are structural/textual, never pixel
// snapshots. Fixture JSON is read from the committed P7b corpus via a
// relative path from web/ — never hand-copied.
//
// Keyboard note: tests use `fireEvent.keyDown` (no @testing-library/user-event
// dependency, assumption 13). A native <button>'s Enter/Space activation is
// browser behaviour that plain fireEvent does not synthesise, so the collapse
// assertion uses a second `fireEvent.click`; Escape is dispatched directly.
// The P13b expanded panel contains no focusable content, so there is still no
// "focus was inside the panel" case to exercise.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, type RenderResult } from "@testing-library/react";

import type { Artifact, RankedVeto } from "@/data/loadArtifact";

import { RankedVetoRow } from "./RankedVetoRow";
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

/**
 * Builds a synthetic `RankedVeto` for the flip-indicator branches a single
 * committed entry cannot exercise.
 *
 * The non-read fields are filled with the smallest values satisfying the wire
 * type: `RankedVetoRow` reads `rank`, `veto_probability`, `per_map`,
 * `p_a_wins_series` and `favorite_flips` for its summary, while the rendered
 * `RankedVetoDetail` reads `actions`, `per_map` and `series_probabilities`
 * (an empty `actions` list simply renders an empty sequence).
 *
 * @param overrides - Fields to replace on the default (a rank-2 veto that
 *   flips the favourite to team B with a 0.05 joint probability).
 * @returns A complete `RankedVeto` value.
 * @throws Nothing.
 */
function makeVeto(overrides: Partial<RankedVeto>): RankedVeto {
  return {
    rank: 2,
    veto_probability: 0.05,
    actions: [],
    per_map: [],
    series_probabilities: [0.3, 0.25, 0.2, 0.25],
    p_a_wins_series: 0.35,
    favorite_flips: true,
    ...overrides,
  };
}

/**
 * Renders one `RankedVetoRow` with the `RankedVetoList`-owned callbacks
 * stubbed, since these are single-row tests (the cross-row mechanic is
 * exercised in `RankedVetoList.test.tsx`).
 *
 * @param veto - The ranked veto entry to render.
 * @param teamAName - Team A's display name.
 * @param teamBName - Team B's display name.
 * @param scorelineLabels - `fixture.scoreline_labels` for the expanded panel.
 * @param index - The row's 0-based position to pass through (default 0).
 * @returns The `@testing-library/react` render result.
 * @throws Nothing — the stubbed `vi.fn()` callbacks are no-ops.
 */
function renderRow(
  veto: RankedVeto,
  teamAName: string,
  teamBName: string,
  scorelineLabels: string[],
  index = 0,
): RenderResult {
  return render(
    <RankedVetoRow
      veto={veto}
      teamAName={teamAName}
      teamBName={teamBName}
      scorelineLabels={scorelineLabels}
      index={index}
      registerToggle={vi.fn()}
      onNavigate={vi.fn()}
    />,
  );
}

/**
 * Returns the disclosure panel element referenced by a toggle's
 * ``aria-controls``, or null when the attribute is absent.
 *
 * The P25 fix removed ``role="region"`` from the panel, so it can no
 * longer be located with ``[role="region"]``; the panel's id is the
 * value of the button's ``aria-controls`` instead.
 *
 * @param button - The toggle button element.
 * @returns The panel element with the id named by ``aria-controls``, or
 *   null when there is no such attribute.
 * @throws Nothing.
 */
function panelOf(button: HTMLElement): HTMLElement | null {
  const panelId = button.getAttribute("aria-controls");
  if (panelId === null) {
    return null;
  }
  return document.getElementById(panelId);
}

const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];
const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];
const DEV_TOP_VETO = DEV_FIXTURE.top_vetos[0];

describe("RankedVetoRow — collapsed summary fields", () => {
  // Real corpus value: edge_low_coverage rank 1 (Lotus, p_a 0.65, joint
  // 0.11, no flip), so maps-played is exercised against a real per_map.
  it("renders rank, veto probability, maps played, favourite and no flip", () => {
    const { container } = renderRow(
      LOW_FIXTURE.top_vetos[0],
      LOW_FIXTURE.team_a.name,
      LOW_FIXTURE.team_b.name,
      LOW_FIXTURE.scoreline_labels,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Rank 1");
    expect(text).toContain("Veto probability 11.0%");
    expect(text).toContain("Plays: Lotus");
    expect(text).toContain("Team A");
    expect(text).toContain("65%");
    expect(text).not.toContain("Flips the favourite");
    // The played map really comes from per_map, not actions.
    expect(LOW_FIXTURE.top_vetos[0].per_map[0].map_name).toBe("Lotus");
  });

  // dev_artifact 9101 rank 1: p_a 0.58 -> team Alpha at 58%, joint 0.42,
  // empty per_map -> the em-dash fallback.
  it("renders a dev_artifact top_vetos entry and the empty-maps fallback", () => {
    const { container } = renderRow(
      DEV_TOP_VETO,
      DEV_FIXTURE.team_a.name,
      DEV_FIXTURE.team_b.name,
      DEV_FIXTURE.scoreline_labels,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Rank 1");
    expect(text).toContain("42.0%");
    expect(text).toContain("Plays: —");
    expect(text).toContain("Team Alpha");
    expect(text).toContain("58%");
  });
});

describe("RankedVetoRow — flip indicator", () => {
  it("shows the accent flip indicator naming the flipped-to team", () => {
    const { container } = renderRow(
      makeVeto({ favorite_flips: true, p_a_wins_series: 0.35 }),
      "Team Alpha",
      "Team Bravo",
      LOW_FIXTURE.scoreline_labels,
    );
    const indicator = container.querySelector(".text-accent");
    expect(indicator).not.toBeNull();
    expect(indicator?.textContent).toContain("Flips the favourite");
    expect(indicator?.textContent).toContain("Team Bravo");
    expect(indicator?.textContent).not.toContain("Team Alpha");
  });

  it("omits the flip indicator when favorite_flips is false", () => {
    const { container } = renderRow(
      makeVeto({ favorite_flips: false, p_a_wins_series: 0.65 }),
      "Team Alpha",
      "Team Bravo",
      LOW_FIXTURE.scoreline_labels,
    );
    expect(container.querySelector(".text-accent")).toBeNull();
    expect(container.textContent ?? "").not.toContain("Flips the favourite");
  });
});

describe("RankedVetoRow — disclosure wiring", () => {
  it("starts collapsed and wires aria-expanded/aria-controls/hidden", () => {
    const { container } = renderRow(
      LOW_FIXTURE.top_vetos[0],
      LOW_FIXTURE.team_a.name,
      LOW_FIXTURE.team_b.name,
      LOW_FIXTURE.scoreline_labels,
    );
    const button = container.querySelector("button");
    expect(button).not.toBeNull();
    if (button === null) {
      throw new Error("toggle button missing");
    }
    const panel = panelOf(button);
    expect(panel).not.toBeNull();
    if (panel === null) {
      throw new Error("disclosure panel missing");
    }
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.textContent).toBe("Show detail");
    expect(button.id).not.toBe("");
    expect(button.getAttribute("aria-controls")).toBe(panel.id);
    expect(panel.hasAttribute("hidden")).toBe(true);

    // P13b replaced the placeholder body with real content: the first veto
    // step sentence from the wire and the scoreline section label both live
    // inside the panel (and the content is in the DOM even while hidden).
    const firstAction = LOW_FIXTURE.top_vetos[0].actions[0];
    expect(panel.textContent).toContain(
      `${firstAction.team_name} bans ${firstAction.map_name}.`,
    );
    expect(panel.textContent).toContain(VETO_SCORELINE_LABEL);
  });

  it("expands on click and collapses again on a second click", () => {
    const { container } = renderRow(
      LOW_FIXTURE.top_vetos[0],
      LOW_FIXTURE.team_a.name,
      LOW_FIXTURE.team_b.name,
      LOW_FIXTURE.scoreline_labels,
    );
    const button = container.querySelector("button");
    if (button === null) {
      throw new Error("toggle button missing");
    }
    const panel = panelOf(button);
    if (panel === null) {
      throw new Error("disclosure panel missing");
    }
    fireEvent.click(button);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(button.textContent).toBe("Hide detail");
    expect(panel.hasAttribute("hidden")).toBe(false);

    fireEvent.click(button);
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.textContent).toBe("Show detail");
    expect(panel.hasAttribute("hidden")).toBe(true);
  });

  it("collapses an open row on Escape and keeps focus on the toggle", () => {
    const { container } = renderRow(
      LOW_FIXTURE.top_vetos[1],
      LOW_FIXTURE.team_a.name,
      LOW_FIXTURE.team_b.name,
      LOW_FIXTURE.scoreline_labels,
      1,
    );
    const button = container.querySelector("button");
    if (button === null) {
      throw new Error("toggle button missing");
    }
    const panel = panelOf(button);
    if (panel === null) {
      throw new Error("disclosure panel missing");
    }
    fireEvent.click(button);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    button.focus();
    expect(document.activeElement).toBe(button);

    fireEvent.keyDown(button, { key: "Escape" });
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(panel.hasAttribute("hidden")).toBe(true);
    expect(document.activeElement).toBe(button);
  });

  it("ignores Escape while the row is already collapsed", () => {
    const { container } = renderRow(
      LOW_FIXTURE.top_vetos[0],
      LOW_FIXTURE.team_a.name,
      LOW_FIXTURE.team_b.name,
      LOW_FIXTURE.scoreline_labels,
    );
    const button = container.querySelector("button");
    if (button === null) {
      throw new Error("toggle button missing");
    }
    button.focus();
    fireEvent.keyDown(button, { key: "Escape" });
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(document.activeElement).toBe(button);
  });
});
