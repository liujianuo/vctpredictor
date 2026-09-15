// @vitest-environment happy-dom
// FavouriteBadge.test.tsx — P11 DOM + pure-function tests for favourite
// selection (plan items 2 + 10).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts (jsdom exceeds vitest's worker-start budget on this
// WSL/drvfs filesystem). Assertions are structural/textual.
//
// Data note (plan item 10's favourite edge case): the committed P7b corpus
// has no fixture with `p_a_wins_series < 0.5` (dev_artifact's four fixtures
// are 0.55/0.59/0.52/0.55, all team_a-favoured; every edge file is also
// team_a-favoured). Per the plan this is recorded as a DATA GAP and tested
// only on the available side; the team_b branch is covered with a synthetic
// value (not a new fixture file, which is P7b authorship and out of scope).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import { FavouriteBadge, favouriteSide } from "./FavouriteBadge";

/** One fixture, narrowed to the fields these tests read. */
interface JsonFixture {
  team_a: { name: string };
  team_b: { name: string };
  overall: { p_a_wins_series: number };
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
 *   and any JSON.parse error on malformed content — a broken fixture must
 *   fail these tests loudly.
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

describe("favouriteSide — pure selection", () => {
  it("classifies above, below, and exactly at 0.5", () => {
    expect(favouriteSide(0.55)).toBe("a");
    expect(favouriteSide(0.45)).toBe("b");
    expect(favouriteSide(0.5)).toBe("even");
    // Non-finite values are outside the schema but must not pick a team.
    expect(favouriteSide(Number.NaN)).toBe("even");
  });
});

describe("FavouriteBadge — rendering", () => {
  // team_a favoured: name + p_a rounded to a whole percent.
  it("names team A and its probability when p_a > 0.5", () => {
    const { container } = render(
      <FavouriteBadge
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        pAWinsSeries={0.55}
      />,
    );
    expect(container.textContent).toContain("Favourite");
    expect(container.textContent).toContain("Team Alpha");
    expect(container.textContent).toContain("55%");
    expect(container.textContent).not.toContain("Team Bravo");
  });

  // team_b favoured: complementary probability (1 - p_a), never p_a itself.
  it("names team B and the complementary probability when p_a < 0.5", () => {
    const { container } = render(
      <FavouriteBadge
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        pAWinsSeries={0.45}
      />,
    );
    expect(container.textContent).toContain("Team Bravo");
    expect(container.textContent).toContain("55%");
    expect(container.textContent).not.toContain("Team Alpha");
  });

  // Exactly 0.5 is a tie, not a silent team_a fallthrough: neutral copy,
  // no team named.
  it("renders a neutral even-matchup label at exactly 0.5", () => {
    const { container } = render(
      <FavouriteBadge
        teamAName="Team Alpha"
        teamBName="Team Bravo"
        pAWinsSeries={0.5}
      />,
    );
    expect(container.textContent).toContain("Even matchup");
    expect(container.textContent).toContain("50%");
    expect(container.textContent).not.toContain("Team Alpha");
    expect(container.textContent).not.toContain("Team Bravo");
  });

  // Real corpus value (dev_artifact 9101: Team Alpha vs Team Bravo, 0.55).
  it("renders the real dev_artifact favourite", () => {
    const fixture = DEV.fixtures[0];
    expect(fixture.overall.p_a_wins_series).toBeGreaterThan(0.5);
    const { container } = render(
      <FavouriteBadge
        teamAName={fixture.team_a.name}
        teamBName={fixture.team_b.name}
        pAWinsSeries={fixture.overall.p_a_wins_series}
      />,
    );
    expect(container.textContent).toContain("Team Alpha");
    expect(container.textContent).toContain("55%");
  });
});
