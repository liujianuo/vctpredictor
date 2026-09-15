// @vitest-environment happy-dom
// FixtureList.test.tsx — P11 DOM tests for the fixture-list container and
// its off-season empty state (plan items 5, 6, 10).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts (jsdom exceeds vitest's worker-start budget on this
// WSL/drvfs filesystem). Assertions are structural/textual, never pixel
// snapshots. Fixture JSON is read from the committed P7b corpus via a
// relative path from web/ — never hand-copied.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import { FixtureList } from "./FixtureList";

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

const DEV = readArtifact("dev_artifact.json");
const OFF_SEASON = readArtifact("edge_off_season.json");

describe("FixtureList — ordinary artifact", () => {
  it("renders one row per fixture and carries the §7.1 fields", () => {
    expect(DEV.fixtures.length).toBe(4);
    const { container } = render(<FixtureList fixtures={DEV.fixtures} />);
    // Row count matches fixtures.length exactly.
    expect(container.querySelectorAll("li").length).toBe(DEV.fixtures.length);
    // No off-season copy leaks into the ordinary render.
    expect(container.textContent).not.toContain("No upcoming fixtures");
    // At least one fixture's fields are all present (9101: Team Alpha vs
    // Team Bravo, team_a favoured at 0.55, mean_band_width 0.20).
    const text = container.textContent ?? "";
    expect(text).toContain("Team Alpha");
    expect(text).toContain("Team Bravo");
    expect(text).toContain("VCT 2026 EMEA — Stage 3");
    expect(text).toContain("Favourite");
    expect(text).toContain("55%");
    const glyphs = container.querySelectorAll('[role="img"]');
    expect(glyphs.length).toBe(DEV.fixtures.length);
    expect(glyphs[0].getAttribute("aria-label")).toBe(
      "Veto sensitivity: moderate, mean band width 0.20",
    );
  });

  // Data gap (plan item 10's favourite edge case): every committed fixture is
  // team_a-favoured (p_a > 0.5), so only that side can be asserted against
  // real data. The team_b branch is covered in FavouriteBadge.test.tsx and
  // FixtureRow.test.tsx with synthetic values; inventing new fixture files is
  // P7b's responsibility, not this milestone's.
  it("records that no committed fixture is team_b-favoured", () => {
    expect(DEV.fixtures.every((f) => f.overall.p_a_wins_series > 0.5)).toBe(
      true,
    );
  });
});

describe("FixtureList — off-season (empty) artifact", () => {
  // §7.1: the off-season case needs designed copy, not a blank page.
  it("renders the designed empty state and no rows", () => {
    expect(OFF_SEASON.fixtures.length).toBe(0);
    const { container } = render(<FixtureList fixtures={OFF_SEASON.fixtures} />);
    expect(container.querySelectorAll("li").length).toBe(0);
    const text = container.textContent ?? "";
    expect(text).toContain("No upcoming fixtures");
    // The explanatory sentence, not a generic "no data" placeholder.
    expect(text).toContain("normal state between competitive stages");
    expect(text).toContain("once the export runs again");
  });
});
