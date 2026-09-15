// @vitest-environment happy-dom
// RankedVetoRow.test.tsx — P13a DOM tests for one ranked-veto row, its
// disclosure toggle, its placeholder panel and its Escape handling
// (plan item 1).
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
// assertion uses a second `fireEvent.click`; Escape is dispatched directly and
// the deeper "focus was inside the panel" case is re-verified once P13b adds
// focusable content (assumption 8).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it, vi } from "vitest";
import { fireEvent, render } from "@testing-library/react";

import type { Artifact, RankedVeto } from "@/data/loadArtifact";

import {
  RANKED_VETO_DETAIL_PLACEHOLDER,
  RankedVetoRow,
} from "./RankedVetoRow";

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
 * The non-read fields (`actions`, `per_map`, `series_probabilities`) are
 * filled with the smallest values satisfying the wire type, because
 * `RankedVetoRow` reads only `rank`, `veto_probability`, `per_map`,
 * `p_a_wins_series` and `favorite_flips`.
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

const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];
const DEV = readArtifact("dev_artifact.json");
const DEV_TOP_VETO = DEV.fixtures[0].top_vetos[0];

describe("RankedVetoRow — collapsed summary fields", () => {
  // Real corpus value: edge_low_coverage rank 1 (Lotus, p_a 0.65, joint
  // 0.11, no flip), so maps-played is exercised against a real per_map.
  it("renders rank, veto probability, maps played, favourite and no flip", () => {
    const { container } = render(
      <RankedVetoRow
        veto={LOW_FIXTURE.top_vetos[0]}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        index={0}
        registerToggle={vi.fn()}
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Rank 1");
    expect(text).toContain("Veto probability 11.0%");
    expect(text).toContain("Plays: Lotus");
    expect(text).toContain("Team A");
    expect(text).toContain("65%");
    expect(text).not.toContain("Flips the favourite");
    // The played map really comes from per_map, not actions (actions is []).
    expect(LOW_FIXTURE.top_vetos[0].per_map[0].map_name).toBe("Lotus");
  });

  // dev_artifact 9101 rank 1: p_a 0.58 -> team Alpha at 58%, joint 0.42,
  // empty per_map -> the em-dash fallback.
  it("renders a dev_artifact top_vetos entry and the empty-maps fallback", () => {
    const { container } = render(
      <RankedVetoRow
        veto={DEV_TOP_VETO}
        teamAName={DEV.fixtures[0].team_a.name}
        teamBName={DEV.fixtures[0].team_b.name}
        index={0}
        registerToggle={vi.fn()}
      />,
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
    const { container } = render(
      <RankedVetoRow
        veto={makeVeto({ favorite_flips: true, p_a_wins_series: 0.35 })}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        index={0}
        registerToggle={vi.fn()}
      />,
    );
    const indicator = container.querySelector(".text-accent");
    expect(indicator).not.toBeNull();
    expect(indicator?.textContent).toContain("Flips the favourite");
    expect(indicator?.textContent).toContain("Team Bravo");
    expect(indicator?.textContent).not.toContain("Team Alpha");
  });

  it("omits the flip indicator when favorite_flips is false", () => {
    const { container } = render(
      <RankedVetoRow
        veto={makeVeto({ favorite_flips: false, p_a_wins_series: 0.65 })}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        index={0}
        registerToggle={vi.fn()}
      />,
    );
    expect(container.querySelector(".text-accent")).toBeNull();
    expect(container.textContent ?? "").not.toContain("Flips the favourite");
  });
});

describe("RankedVetoRow — disclosure wiring", () => {
  it("starts collapsed and wires aria-expanded/aria-controls/labelledby/hidden", () => {
    const { container } = render(
      <RankedVetoRow
        veto={LOW_FIXTURE.top_vetos[0]}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        index={0}
        registerToggle={vi.fn()}
      />,
    );
    const button = container.querySelector("button");
    const panel = container.querySelector<HTMLElement>('[role="region"]');
    expect(button).not.toBeNull();
    expect(panel).not.toBeNull();
    if (button === null || panel === null) {
      throw new Error("toggle button or panel missing");
    }
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.textContent).toBe("Show detail");
    expect(button.id).not.toBe("");
    expect(button.getAttribute("aria-controls")).toBe(panel.id);
    expect(panel.getAttribute("aria-labelledby")).toBe(button.id);
    expect(panel.hasAttribute("hidden")).toBe(true);
    expect(panel.textContent).toBe(RANKED_VETO_DETAIL_PLACEHOLDER);
  });

  it("expands on click and collapses again on a second click", () => {
    const { container } = render(
      <RankedVetoRow
        veto={LOW_FIXTURE.top_vetos[0]}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        index={0}
        registerToggle={vi.fn()}
      />,
    );
    const button = container.querySelector("button");
    const panel = container.querySelector<HTMLElement>('[role="region"]');
    if (button === null || panel === null) {
      throw new Error("toggle button or panel missing");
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
    const { container } = render(
      <RankedVetoRow
        veto={LOW_FIXTURE.top_vetos[1]}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        index={1}
        registerToggle={vi.fn()}
      />,
    );
    const button = container.querySelector("button");
    const panel = container.querySelector<HTMLElement>('[role="region"]');
    if (button === null || panel === null) {
      throw new Error("toggle button or panel missing");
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
    const { container } = render(
      <RankedVetoRow
        veto={LOW_FIXTURE.top_vetos[0]}
        teamAName={LOW_FIXTURE.team_a.name}
        teamBName={LOW_FIXTURE.team_b.name}
        index={0}
        registerToggle={vi.fn()}
      />,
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
