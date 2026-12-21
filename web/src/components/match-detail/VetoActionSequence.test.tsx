// @vitest-environment happy-dom
// VetoActionSequence.test.tsx — P13b DOM tests for the seven-step veto
// sequence (plan item 2).
//
// Environment note: happy-dom per vitest.config.ts (jsdom exceeds vitest's
// worker-start budget on this WSL/drvfs filesystem). Assertions are
// structural/textual. Fixture values are read from the committed P7b corpus
// via a relative path from web/ — never hand-copied.
//
// What each case pins:
//   (a) dev_artifact's first fixture top_vetos[0].actions — all seven
//       sentences in wire step order (including the decider's no-team
//       sentence) render inside one real <ol>;
//   (b) a explicit-order synthetic array — the component never re-sorts by
//       step_index, and the exact ban/pick wording is pinned.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, VetoAction } from "@/data/loadArtifact";

import { VetoActionSequence } from "./VetoActionSequence";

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

/** The rendered text of each `<li>` in document order. */
function stepTexts(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll("ol li")).map(
    (li) => li.textContent ?? "",
  );
}

const DEV = readArtifact("dev_artifact.json");
const DEV_ACTIONS = DEV.fixtures[0].top_vetos[0].actions;

describe("VetoActionSequence — dev_artifact wire-order sequence", () => {
  it("renders seven steps as one real <ol> with exact sentences in step order", () => {
    const { container } = render(<VetoActionSequence actions={DEV_ACTIONS} />);

    // Seven actions, step_index 0..6, so seven list items.
    expect(DEV_ACTIONS.length).toBe(7);
    expect(DEV_ACTIONS.map((action) => action.step_index)).toEqual([
      0, 1, 2, 3, 4, 5, 6,
    ]);
    expect(container.querySelectorAll("ol").length).toBe(1);
    expect(stepTexts(container)).toEqual([
      "Team Alpha bans Ascent.",
      "Team Bravo bans Bind.",
      "Team Alpha picks Lotus.",
      "Team Bravo picks Split.",
      "Team Alpha bans Haven.",
      "Team Bravo bans Pearl.",
      "Sunset is the decider.",
    ]);
  });

  it("renders the decider with no team clause (team_name is null)", () => {
    const { container } = render(<VetoActionSequence actions={DEV_ACTIONS} />);
    const decider = DEV_ACTIONS[6];
    expect(decider.action).toBe("decider");
    expect(decider.team_name).toBeNull();
    const last = stepTexts(container)[6];
    expect(last).toBe("Sunset is the decider.");
    expect(last).not.toContain("Team");
  });
});

describe("VetoActionSequence — acting-side swatches (P40)", () => {
  it("marks team A and team B ban/pick steps and leaves the decider bare", () => {
    const fixture = DEV.fixtures[0];
    const { container } = render(
      <VetoActionSequence
        actions={DEV_ACTIONS}
        teamAId={fixture.team_a.id}
        teamBId={fixture.team_b.id}
      />,
    );
    const sides = Array.from(
      container.querySelectorAll("ol li [data-side-swatch]"),
    ).map((el) => el.getAttribute("data-side-swatch"));
    expect(sides).toEqual(["a", "b", "a", "b", "a", "b"]);
    // Sentences are unchanged by the decorative swatch.
    expect(stepTexts(container)).toEqual([
      "Team Alpha bans Ascent.",
      "Team Bravo bans Bind.",
      "Team Alpha picks Lotus.",
      "Team Bravo picks Split.",
      "Team Alpha bans Haven.",
      "Team Bravo bans Pearl.",
      "Sunset is the decider.",
    ]);
    // The decider step carries no swatch.
    const items = container.querySelectorAll("ol li");
    expect(
      items[6].querySelectorAll("[data-side-swatch]"),
    ).toHaveLength(0);
  });

  it("renders no swatches when the team ids are missing", () => {
    const { container } = render(<VetoActionSequence actions={DEV_ACTIONS} />);
    expect(container.querySelectorAll("[data-side-swatch]")).toHaveLength(0);
  });

  it("renders no swatch for a team id matching neither side", () => {
    const { container } = render(
      <VetoActionSequence
        actions={DEV_ACTIONS}
        teamAId="unknown-a"
        teamBId="unknown-b"
      />,
    );
    expect(container.querySelectorAll("[data-side-swatch]")).toHaveLength(0);
  });
});

describe("VetoActionSequence — never re-sorts", () => {
  it("renders a deliberately out-of-order array exactly as given", () => {
    const outOfOrder: VetoAction[] = [
      {
        step_index: 6,
        team: null,
        team_name: null,
        action: "decider",
        map_name: "Ancient",
      },
      {
        step_index: 0,
        team: "1",
        team_name: "NAVI",
        action: "ban",
        map_name: "Mirage",
      },
      {
        step_index: 2,
        team: "2",
        team_name: "FaZe",
        action: "pick",
        map_name: "Inferno",
      },
    ];
    const { container } = render(
      <VetoActionSequence actions={outOfOrder} />,
    );
    // The exact ban/pick wording is pinned here; the decider keeps its
    // no-team sentence. Document order is the input order, not sorted.
    expect(stepTexts(container)).toEqual([
      "Ancient is the decider.",
      "NAVI bans Mirage.",
      "FaZe picks Inferno.",
    ]);
  });
});
